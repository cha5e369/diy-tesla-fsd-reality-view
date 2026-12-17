"""What every pixel of every camera is: the semantic classes of the live mode.

SEM_NAMES lists them: road, lane marking, sidewalk, terrain (the ground); building; wall, fence, pole, traffic light,
traffic sign (structures); vegetation; sky; person, rider, car, truck, bus, train, motorcycle, bicycle (what moves).
They go into the voxel map (rv/live/voxelmap.py: one class per voxel, by weighted majority over the frames that saw
it), out of it as the structured scene (rv/live/scene.py: the street surface, building fronts, poles, signs, traffic
lights, trees) and, for what moves, into the same class codes YOLO gives (rv/segment.py), so they also keep cars and
people out of the static map.

Backends follow rv/live/depth.py: RGB in [0, 1] as (B, 3, H, W) on the device, the normalisation inside the network
wrapper (a TensorRT engine, an ONNX model and PyTorch see the same input), out come the logits of the 19 Cityscapes
classes at any resolution (SegFormer: a quarter of the input):
  trt:PATH      TensorRT engine (tools/export_live_models.py sem): the Jetson path
  onnx:PATH     ONNX Runtime; any network trained on the 19 Cityscapes classes with this input convention fits
  hf[:MODEL]    PyTorch + transformers: SegFormer fine-tuned on Cityscapes (default B0, 3.7 M parameters)
  hf-random     an untrained SegFormer-B0 (plumbing and speed tests, no download)
  gt            the synthetic street's ground truth (tests)          none: off

Cityscapes has no lane-marking class (paint is "road"): lane_markings() marks road pixels that are clearly brighter
than the road around them and white or yellow.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

SEM_NAMES = ("unlabeled", "road", "lane_marking", "sidewalk", "terrain", "building", "wall", "fence", "pole",
             "traffic_light", "traffic_sign", "vegetation", "sky", "person", "rider", "car", "truck", "bus", "train",
             "motorcycle", "bicycle")
SEM = {n: i for i, n in enumerate(SEM_NAMES)}
N_SEM = len(SEM_NAMES)
GROUND = (SEM["road"], SEM["lane_marking"], SEM["sidewalk"], SEM["terrain"])
STRUCTURE = (SEM["wall"], SEM["fence"], SEM["pole"], SEM["traffic_light"], SEM["traffic_sign"])
MOVABLE = (SEM["person"], SEM["rider"], SEM["car"], SEM["truck"], SEM["bus"], SEM["train"], SEM["motorcycle"],
           SEM["bicycle"])
# colours of the classes (Cityscapes' palette, lane markings white): the client's "classes" view, debug images
PALETTE = {"unlabeled": (120, 120, 120), "road": (128, 64, 128), "lane_marking": (255, 255, 255),
           "sidewalk": (244, 35, 232), "terrain": (152, 251, 152), "building": (70, 70, 70), "wall": (102, 102, 156),
           "fence": (190, 153, 153), "pole": (153, 153, 153), "traffic_light": (250, 170, 30),
           "traffic_sign": (220, 220, 0), "vegetation": (107, 142, 35), "sky": (70, 130, 180),
           "person": (220, 20, 60), "rider": (255, 0, 0), "car": (0, 0, 142), "truck": (0, 0, 70), "bus": (0, 60, 100),
           "train": (0, 80, 100), "motorcycle": (0, 0, 230), "bicycle": (119, 11, 32)}
# the 19 Cityscapes train ids (the order of every Cityscapes-trained network) -> our classes
CITYSCAPES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic_light", "traffic_sign", "vegetation",
              "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
# movable classes -> the YOLO class codes of rv/segment.py (so the tracker's class vote works on either)
_CODE = {"person": 2, "rider": 2, "bicycle": 3, "car": 4, "motorcycle": 5, "bus": 6, "train": 7, "truck": 8}
DEFAULT_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def code_lut(device="cpu"):
    """SEM class -> rv/segment.py class code (0 for everything that does not move)."""
    lut = torch.zeros(N_SEM, dtype=torch.uint8)
    for n, c in _CODE.items():
        lut[SEM[n]] = c
    return lut.to(device)


def palette_list():
    return [list(PALETTE[n]) for n in SEM_NAMES]


def _norm_name(s):
    return str(s).lower().replace(" ", "_").replace("-", "_")


def train_id_lut(id2label=None, device="cpu"):
    """Network output index -> SEM class. id2label from a Hugging Face config when there is one (its names), else
    the standard Cityscapes order."""
    names = [id2label[i] for i in sorted(id2label, key=int)] if id2label else CITYSCAPES
    syn = {"trafficlight": "traffic_light", "trafficsign": "traffic_sign", "motorbike": "motorcycle", "bike": "bicycle"}
    lut = []
    for n in names:
        k = _norm_name(n)
        k = syn.get(k.replace("_", ""), k)
        lut.append(SEM.get(k, 0))
    return torch.tensor(lut, dtype=torch.uint8, device=device)


# ------------------------------------------------------------------------------------------------- networks
def load_segformer(model_id=DEFAULT_MODEL, random_init=False):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    if random_init:
        torch.manual_seed(0)
        cfg = SegformerConfig(num_labels=19, id2label={i: n for i, n in enumerate(CITYSCAPES)},
                              label2id={n: i for i, n in enumerate(CITYSCAPES)})
        return SegformerForSemanticSegmentation(cfg)
    return SegformerForSemanticSegmentation.from_pretrained(model_id)


class SegNet(torch.nn.Module):
    """RGB [0, 1] (B, 3, H, W) -> class logits (B, C, h, w): the export / inference wrapper."""

    def __init__(self, hf_model):
        super().__init__()
        self.m = hf_model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m(pixel_values=(x - self.mean) / self.std).logits


class TorchSem:
    def __init__(self, model_id=DEFAULT_MODEL, device="cuda", half=None, random_init=False):
        self.device = torch.device(device)
        self.half = (self.device.type == "cuda") if half is None else half
        hf = load_segformer(model_id, random_init)
        net = SegNet(hf).eval().to(self.device)
        self.net = net.half() if self.half else net
        self.lut = train_id_lut(getattr(hf.config, "id2label", None), self.device)
        self.label = ("untrained SegFormer-B0 (plumbing tests)" if random_init else f"hf:{model_id}") + \
            (" (fp16)" if self.half else "")

    @torch.inference_mode()
    def __call__(self, x):
        return self.net(x.half() if self.half else x).float()


class TRTSem:
    def __init__(self, path, device="cuda"):
        from rv.live.depth import TRTModule
        self.mod = TRTModule(path, device)
        self.size = (int(self.mod.in_shape[3]), int(self.mod.in_shape[2]))
        self.lut = train_id_lut(None, device)
        self.label = f"trt:{os.path.basename(path)}"

    @torch.inference_mode()
    def __call__(self, x):
        h, w = x.shape[-2:]
        if (w, h) != self.size:
            x = F.interpolate(x, size=self.size[::-1], mode="bilinear", align_corners=False)
        return self.mod(x).float()


class ONNXSem:
    def __init__(self, path, device="cpu"):
        import onnxruntime as ort
        prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider") if p in ort.get_available_providers()
                and torch.device(device).type == "cuda"] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, providers=prov)
        self.inp = self.sess.get_inputs()[0]
        self.out = self.sess.get_outputs()[0].name
        shp = self.inp.shape
        self.size = (int(shp[3]), int(shp[2])) if isinstance(shp[3], int) else None
        self.lut = train_id_lut(None, device)
        self.label = f"onnx:{os.path.basename(path)} ({prov[0]})"

    @torch.inference_mode()
    def __call__(self, x):
        h, w = x.shape[-2:]
        xi = x if self.size is None or (w, h) == self.size else \
            F.interpolate(x, size=self.size[::-1], mode="bilinear", align_corners=False)
        return torch.from_numpy(self.sess.run([self.out], {self.inp.name: xi.float().cpu().numpy()})[0]).to(x.device)


def make_sem_backend(spec, device):
    """'trt:PATH' | 'onnx:PATH' | 'hf[:MODEL_ID]' | 'hf-random' | 'gt' | 'none' -> backend or None (gt, none)."""
    kind, _, arg = spec.partition(":")
    if kind == "trt":
        return TRTSem(arg, device)
    if kind == "onnx":
        return ONNXSem(arg, device)
    if kind == "hf":
        return TorchSem(arg or DEFAULT_MODEL, device)
    if kind == "hf-random":
        return TorchSem(device=device, random_init=True)
    if kind in ("gt", "none"):
        return None
    raise ValueError(f"unknown semantic backend {spec!r}")


# ------------------------------------------------------------------------------------------------- post-processing
@torch.inference_mode()
def logits_to_sem(logits, out_hw, lut):
    """Logits (B, C, h, w) -> (classes uint8 (B, H, W) in SEM codes, confidence float (B, H, W) 0..1), the logits
    bilinearly upsampled first (sharper borders than upsampling the class map)."""
    up = F.interpolate(logits.float(), size=tuple(out_hw), mode="bilinear", align_corners=False)
    conf, k = up.softmax(1).max(1)
    return lut[k], conf


@torch.inference_mode()
def lane_markings(x, cls, delta=0.11, min_l=0.4, win_frac=0.07):
    """x RGB [0, 1] (B, 3, H, W), cls (B, H, W) SEM codes -> cls with the paint on the road marked lane_marking:
    road pixels brighter than the road around them (mean over a window of ~7 % of the width) by `delta`, and white
    (unsaturated) or yellow."""
    road = (cls == SEM["road"]).float()[:, None]
    if not bool(road.any()):
        return cls
    lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    k = max(5, int(cls.shape[-1] * win_frac) | 1)
    num = F.avg_pool2d(lum * road, k, 1, k // 2, count_include_pad=False)
    den = F.avg_pool2d(road, k, 1, k // 2, count_include_pad=False)
    local = num / den.clamp(min=1e-3)
    mx, mn = x.max(1, keepdim=True)[0], x.min(1, keepdim=True)[0]
    white = (mx - mn) < 0.22 * mx.clamp(min=1e-3)
    yellow = (x[:, 0:1] > 0.5) & (x[:, 1:2] > 0.4) & (x[:, 2:3] < 0.65 * x[:, 1:2])
    mark = (road > 0) & (den > 0.25) & (lum > local + delta) & (lum > min_l) & (white | yellow)
    return torch.where(mark[:, 0], torch.full_like(cls, SEM["lane_marking"]), cls)


def corrupt(sem, p, rng, block=6):
    """Model-like errors for tests (numpy, one image): a share p of block x block patches gets a wrong class (one of
    the classes present nearby), and the borders between classes move by a pixel either way."""
    import cv2
    if p <= 0:
        return sem
    out = sem.copy()
    h, w = sem.shape
    gh, gw = -(-h // block), -(-w // block)
    hit = rng.random((gh, gw)) < p
    present = np.unique(sem)
    for by, bx in zip(*np.nonzero(hit)):
        out[by * block:(by + 1) * block, bx * block:(bx + 1) * block] = present[rng.integers(len(present))]
    # 1-px border jitter: dilate a random half of the classes
    for c in present[rng.random(len(present)) < 0.5]:
        grown = cv2.dilate((sem == c).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[grown & (rng.random((h, w)) < 0.5)] = c
    return out


# ------------------------------------------------------------------------------------------------- the stage
class SemanticStage:
    """Runs the network on some cameras per frame, so its cost stays bounded with many cameras: with per_frame = 1
    the main camera every other frame and the others in turn in between; with more, the main camera every frame and
    per_frame - 1 others in turn. Static classes hardly change from frame to frame, so the map, which keeps a class
    per voxel, is filled in by all cameras over a few frames; only fresh results are used (no stale classes on a
    moving car)."""

    def __init__(self, backend, in_size, per_frame=1, device="cuda", markings=True):
        self.net, self.in_size, self.per_frame = backend, tuple(in_size), max(1, int(per_frame))
        self.dev = torch.device(device)
        self.markings = markings
        self.k, self.n = 0, 0

    def select(self, n):
        """Indices of the cameras to segment this frame (0 = the main camera)."""
        self.n += 1
        if n <= self.per_frame:
            return list(range(n))
        others = n - 1
        if self.per_frame == 1:
            if self.n % 2:
                return [0]
            self.k += 1
            return [1 + (self.k - 1) % others]
        take = [1 + (self.k + j) % others for j in range(self.per_frame - 1)]
        self.k += self.per_frame - 1
        return [0] + sorted(set(take))

    @torch.inference_mode()
    def __call__(self, imgs):
        """imgs: list of RGB uint8 (H, W, 3) at the depth size -> (classes uint8 (B, H, W), confidence (B, H, W))."""
        x = torch.from_numpy(np.stack(imgs)).to(self.dev).permute(0, 3, 1, 2).float() / 255
        h, w = x.shape[-2:]
        iw, ih = self.in_size
        xin = x if (w, h) == (iw, ih) else F.interpolate(x, size=(ih, iw), mode="bilinear", align_corners=False)
        cls, conf = logits_to_sem(self.net(xin), (h, w), self.net.lut)
        if self.markings:
            cls = lane_markings(x, cls)
        return cls, conf


__all__ = ["SEM_NAMES", "SEM", "N_SEM", "GROUND", "STRUCTURE", "MOVABLE", "PALETTE", "CITYSCAPES", "DEFAULT_MODEL",
           "code_lut", "palette_list", "train_id_lut", "load_segformer", "SegNet", "TorchSem", "TRTSem", "ONNXSem",
           "make_sem_backend", "logits_to_sem", "lane_markings", "corrupt", "SemanticStage"]
