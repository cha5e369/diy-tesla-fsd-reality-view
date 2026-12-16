"""Metric depth for the live mode, from fast to accurate:

  trt:PATH          Depth Anything V2 as a TensorRT engine (tools/export_live_models.py): the Jetson path, FP16,
                    ~25-45 ms per 518x294 frame on an Orin NX (published numbers, see LIVE.md)
  onnx:PATH         the same network through ONNX Runtime (CUDA / TensorRT / CPU execution providers)
  hf:MODEL_ID       PyTorch + transformers (FP16 on CUDA); default the outdoor metric Small model
  depthpro:S|B|L|H  Apple Depth Pro 2 (rv/depth.py), the offline pipeline's model: desktop GPUs only
  gt                the synthetic source's ground truth (tests)

Every backend takes RGB in [0, 1] as a (B, 3, H, W) tensor on the device and returns metres as (B, H, W); the
normalisation lives inside the network wrapper, so the TensorRT engine and the PyTorch model see the same input.
The input size must be a multiple of 14 (ViT patches): 392x224, 518x294, 728x406 for 16:9.
"""
import os

import torch
import torch.nn.functional as F

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def small_metric_config(max_depth=80):
    """The configuration of Depth Anything V2 Small, metric (as published on the Hugging Face hub): lets tests and
    the exporter build the network without downloading weights (--random)."""
    from transformers import DepthAnythingConfig, Dinov2Config
    bb = Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, mlp_ratio=4, image_size=518,
                      patch_size=14, out_features=["stage3", "stage6", "stage9", "stage12"],
                      out_indices=[3, 6, 9, 12], reshape_hidden_states=False, apply_layernorm=True)
    return DepthAnythingConfig(backbone_config=bb, neck_hidden_sizes=[48, 96, 192, 384], fusion_hidden_size=64,
                               reassemble_factors=[4, 2, 1, 0.5], head_hidden_size=32, depth_estimation_type="metric",
                               max_depth=max_depth)


def load_hf(model_id=DEFAULT_MODEL, random_init=False):
    from transformers import AutoModelForDepthEstimation, DepthAnythingForDepthEstimation
    if random_init:
        torch.manual_seed(0)
        return DepthAnythingForDepthEstimation(small_metric_config())
    return AutoModelForDepthEstimation.from_pretrained(model_id)


class DepthNet(torch.nn.Module):
    """RGB [0, 1] (B, 3, H, W) -> metric depth (B, H, W); the export / inference wrapper."""

    def __init__(self, hf_model):
        super().__init__()
        self.m = hf_model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m(pixel_values=(x - self.mean) / self.std).predicted_depth


def snap14(w, h):
    return int(round(w / 14)) * 14, int(round(h / 14)) * 14


class TorchDepth:
    name = "torch"

    def __init__(self, model_id=DEFAULT_MODEL, device="cuda", half=None, random_init=False):
        self.device = torch.device(device)
        self.half = (self.device.type == "cuda") if half is None else half
        net = DepthNet(load_hf(model_id, random_init)).eval().to(self.device)
        self.net = net.half() if self.half else net
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.label = ("untrained Depth Anything V2 Small (plumbing tests)" if random_init else f"hf:{model_id}") + \
            (" (fp16)" if self.half else "")

    @torch.inference_mode()
    def __call__(self, x):
        h, w = x.shape[-2:]
        h14, w14 = snap14(w, h)[::-1]
        if (h14, w14) != (h, w):
            x = F.interpolate(x, size=(h14, w14), mode="bilinear", align_corners=False)
        d = self.net(x.half() if self.half else x).float()
        if d.shape[-2:] != (h, w):
            d = F.interpolate(d[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return d


class TRTModule:
    """A TensorRT engine with one input and one output, run on torch tensors (no copies, no pycuda): the buffers
    are torch CUDA tensors and the engine is enqueued on torch's current stream (TensorRT 10 API)."""

    def __init__(self, path, device="cuda"):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load the TensorRT engine {path} (built for another TensorRT / GPU?)")
        self.ctx = self.engine.create_execution_context()
        self.device = torch.device(device)
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        ins = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(ins) != 1 or len(outs) != 1:
            raise ValueError(f"expected one input and one output, got {ins} -> {outs}")
        self.inp, self.out = ins[0], outs[0]
        tdt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int8: torch.int8}
        self.in_dtype = tdt[self.engine.get_tensor_dtype(self.inp)]
        self.out_dtype = tdt[self.engine.get_tensor_dtype(self.out)]
        self.in_shape = tuple(self.engine.get_tensor_shape(self.inp))            # -1 = dynamic (the batch)
        prof = self.engine.get_tensor_profile_shape(self.inp, 0) if -1 in self.in_shape else None
        self.max_batch = int(prof[2][0]) if prof is not None else int(self.in_shape[0])

    def __call__(self, x):
        x = x.to(self.device, self.in_dtype).contiguous()
        outs = []
        for s in range(0, x.shape[0], self.max_batch):                   # larger batches: in engine-sized pieces
            xb = x[s:s + self.max_batch].contiguous()
            if -1 in self.in_shape:
                self.ctx.set_input_shape(self.inp, tuple(xb.shape))
            y = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=self.out_dtype, device=self.device)
            self.ctx.set_tensor_address(self.inp, xb.data_ptr())
            self.ctx.set_tensor_address(self.out, y.data_ptr())
            if not self.ctx.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            outs.append(y)
        return outs[0] if len(outs) == 1 else torch.cat(outs)


class TRTDepth:
    name = "trt"

    def __init__(self, path, device="cuda"):
        self.mod = TRTModule(path, device)
        self.size = (int(self.mod.in_shape[3]), int(self.mod.in_shape[2]))     # (w, h) the engine was built for
        self.label = f"trt:{os.path.basename(path)}"

    @torch.inference_mode()
    def __call__(self, x):
        h, w = x.shape[-2:]
        if (w, h) != self.size:
            x = F.interpolate(x, size=self.size[::-1], mode="bilinear", align_corners=False)
        d = self.mod(x).float()
        if d.dim() == 4:
            d = d[:, 0]
        if (w, h) != self.size:
            d = F.interpolate(d[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return d


class ONNXDepth:
    name = "onnx"

    def __init__(self, path, device="cpu"):
        import onnxruntime as ort
        prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider") if p in ort.get_available_providers()
                and torch.device(device).type == "cuda"] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, providers=prov)
        self.inp = self.sess.get_inputs()[0]
        self.out = self.sess.get_outputs()[0].name
        shp = self.inp.shape
        self.size = (int(shp[3]), int(shp[2])) if isinstance(shp[3], int) else None
        self.label = f"onnx:{os.path.basename(path)} ({prov[0]})"

    @torch.inference_mode()
    def __call__(self, x):
        h, w = x.shape[-2:]
        xi = x if self.size is None or (w, h) == self.size else \
            F.interpolate(x, size=self.size[::-1], mode="bilinear", align_corners=False)
        d = torch.from_numpy(self.sess.run([self.out], {self.inp.name: xi.float().cpu().numpy()})[0]).to(x.device)
        if d.dim() == 4:
            d = d[:, 0]
        if d.shape[-2:] != (h, w):
            d = F.interpolate(d[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return d


class DepthProDepth:
    """rv/depth.py's Apple Depth Pro 2, frame by frame (no temporal window: that would add latency)."""
    name = "depthpro"

    def __init__(self, size="S", device="cuda"):
        from rv.depth import DepthEngine
        self.eng = DepthEngine(size, device, window=1)
        self.label = f"depthpro:{size}"

    @torch.inference_mode()
    def __call__(self, x):
        outs = []
        for im in x:
            u8 = (im.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
            d, _ = next(iter(self.eng.video([u8], f_px=None)))
            outs.append(torch.from_numpy(d).to(x.device))
        return torch.stack(outs)


def make_backend(spec, device):
    """'trt:PATH' | 'onnx:PATH' | 'hf[:MODEL_ID]' | 'hf-random' | 'depthpro[:S]' | 'gt'."""
    kind, _, arg = spec.partition(":")
    if kind == "trt":
        return TRTDepth(arg, device)
    if kind == "onnx":
        return ONNXDepth(arg, device)
    if kind == "hf":
        return TorchDepth(arg or DEFAULT_MODEL, device)
    if kind == "hf-random":                              # untrained network: plumbing and speed tests only
        return TorchDepth(device=device, random_init=True)
    if kind == "depthpro":
        return DepthProDepth(arg or "S", device)
    if kind == "gt":
        return None
    raise ValueError(f"unknown depth backend {spec!r}")


@torch.inference_mode()
def clean_depth(d, max_depth=40.0, min_depth=0.8, edge_rel=0.04):
    """(B, H, W) metres -> same with 0 where invalid: beyond max_depth (and the network's sky), closer than
    min_depth (the hood), and on depth edges, where a pixel blends foreground and background ("flying pixels" that
    would draw streaks between a car and the wall behind it).
    Edges are found with the second difference (how far a pixel is from the mean of its two neighbours, along x
    and along y): a slanted surface - the road far ahead changes by ~7 % per image row at 20 m - is smooth and
    stays, a step between two surfaces does not."""
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    p = F.pad(d[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    c = p[:, 1:-1, 1:-1]
    dev = torch.maximum((c - 0.5 * (p[:, 1:-1, 2:] + p[:, 1:-1, :-2])).abs(),
                        (c - 0.5 * (p[:, 2:, 1:-1] + p[:, :-2, 1:-1])).abs())
    edge = (dev > edge_rel * c.clamp(min=1e-3)).float()
    edge = F.max_pool2d(edge[:, None], 3, 1, 1)[:, 0] > 0
    ok = (d > min_depth) & (d < max_depth) & ~edge
    return torch.where(ok, d, torch.zeros_like(d))


def benchmark(backend, size, batch=1, device="cuda", n=20):
    """Mean milliseconds per call at (w, h) and batch."""
    import time
    w, h = size
    x = torch.rand(batch, 3, h, w, device=device)
    for _ in range(3):
        backend(x)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        backend(x)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


__all__ = ["DEFAULT_MODEL", "DepthNet", "TorchDepth", "TRTDepth", "ONNXDepth", "DepthProDepth", "TRTModule",
           "make_backend", "clean_depth", "benchmark", "snap14", "small_metric_config", "load_hf"]
