#!/usr/bin/env python3
"""Export the live mode's networks for fast inference, ideally ON the Jetson that runs them (a TensorRT engine is
tied to the GPU and the TensorRT version it was built with).

  # depth: Depth Anything V2 Small (metric, outdoor) -> ONNX -> TensorRT FP16, batch 1..4 (one per camera)
  python tools/export_live_models.py depth --size 518x294 --max-batch 4 --out weights/live
  # segmentation: YOLO11-seg -> TensorRT FP16 at the size the live server feeds it
  python tools/export_live_models.py yolo --model yolo11n-seg.pt --size 518x294 --out weights/live
  # semantic classes: SegFormer (Cityscapes) -> ONNX -> TensorRT FP16 at the preset's input size, batch 1..N
  python tools/export_live_models.py sem --size 512x256 --max-batch 2 --out weights/live

The depth step writes weights/live/da2s_metric_<W>x<H>.onnx and, where TensorRT's Python package is present
(JetPack has it), da2s_metric_<W>x<H>_fp16.plan; the sem step segformer_<W>x<H>.onnx / _fp16.plan; rt/live.py
picks these up by name (--depth auto, --sem auto). --random exports an untrained network of the same shape (no
download; for testing the toolchain only).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rv.live.depth import DEFAULT_MODEL, DepthNet, load_hf, snap14  # noqa: E402


def export_onnx(model_id, w, h, path, random_init=False, opset=17):
    net = DepthNet(load_hf(model_id, random_init)).eval()
    x = torch.rand(1, 3, h, w)
    kw = dict(input_names=["image"], output_names=["depth"], opset_version=opset, do_constant_folding=True,
              dynamic_axes={"image": {0: "batch"}, "depth": {0: "batch"}})
    t = time.time()
    try:                                                 # the TorchScript exporter: stable for this graph
        torch.onnx.export(net, (x,), path, dynamo=False, **kw)
    except TypeError:                                    # older torch without the dynamo switch
        torch.onnx.export(net, (x,), path, **kw)
    print(f"ONNX: {path} ({os.path.getsize(path) / 1e6:.1f} MB, {time.time() - t:.0f} s)")
    return net, x


def check_onnx(net, x, path):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = net(x).numpy()
    out = s.run(None, {"image": x.numpy()})[0]
    err = float(abs(out - ref).max())
    print(f"ONNX Runtime vs PyTorch: max abs difference {err:.2e} m")
    return err


def build_engine(onnx_path, plan_path, w, h, max_batch=4, opt_batch=1, fp16=True, workspace_gb=2):
    """TensorRT engine with a dynamic batch (1..max_batch) and a fixed image size (dynamic spatial shapes make
    ViT engines slower). Python builder API, so no trtexec is needed."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    try:
        network = builder.create_network(0 if flag is None else 1 << int(flag))
    except TypeError:
        network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb) << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    name = network.get_input(0).name
    prof.set_shape(name, (1, 3, h, w), (min(opt_batch, max_batch), 3, h, w), (max_batch, 3, h, w))
    config.add_optimization_profile(prof)
    t = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed (see the log above)")
    with open(plan_path, "wb") as f:
        f.write(plan)
    print(f"TensorRT: {plan_path} ({os.path.getsize(plan_path) / 1e6:.1f} MB, {time.time() - t:.0f} s)")


def cmd_depth(a):
    w, h = snap14(*(int(v) for v in a.size.split("x")))
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"da2s_metric_{w}x{h}")
    net, x = export_onnx(a.model, w, h, base + ".onnx", a.random)
    try:
        check_onnx(net, x, base + ".onnx")
    except ImportError:
        print("(onnxruntime not installed: skipped the check)")
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        print("TensorRT's Python package is missing here: copy the .onnx to the Jetson and run this there")
        return
    build_engine(base + ".onnx", base + ("_fp16.plan" if a.fp16 else "_fp32.plan"), w, h, a.max_batch,
                 a.opt_batch, a.fp16)


def cmd_sem(a):
    from rv.live.semantics import SegNet, load_segformer
    w, h = (int(-(-int(v) // 32) * 32) for v in a.size.split("x"))         # SegFormer: multiples of 32
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"segformer_{w}x{h}")
    net = SegNet(load_segformer(a.model, a.random)).eval()
    x = torch.rand(1, 3, h, w)
    kw = dict(input_names=["image"], output_names=["logits"], opset_version=17, do_constant_folding=True,
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    t = time.time()
    try:
        torch.onnx.export(net, (x,), base + ".onnx", dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net, (x,), base + ".onnx", **kw)
    print(f"ONNX: {base}.onnx ({os.path.getsize(base + '.onnx') / 1e6:.1f} MB, {time.time() - t:.0f} s)")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(base + ".onnx", providers=["CPUExecutionProvider"])
        xb = torch.rand(2, 3, h, w)
        with torch.no_grad():
            ref = net(xb).numpy()
        out = sess.run(None, {"image": xb.numpy()})[0]
        agree = float((out.argmax(1) == ref.argmax(1)).mean())
        print(f"ONNX Runtime vs PyTorch (batch 2): logits max abs difference {float(abs(out - ref).max()):.2e}, "
              f"classes agree on {agree * 100:.2f} % of pixels")
    except ImportError:
        print("(onnxruntime not installed: skipped the check)")
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        print("TensorRT's Python package is missing here: copy the .onnx to the Jetson and run this there")
        return
    build_engine(base + ".onnx", base + ("_fp16.plan" if a.fp16 else "_fp32.plan"), w, h, a.max_batch, a.opt_batch,
                 a.fp16)


def cmd_yolo(a):
    from ultralytics import YOLO
    w, h = (int(v) for v in a.size.split("x"))
    imgsz = [int(-(-h // 32) * 32), int(-(-w // 32) * 32)]          # what rt/live.py feeds it, padded to stride 32
    m = YOLO(a.model)
    try:
        path = m.export(format="engine", imgsz=imgsz, half=a.fp16, device=0, batch=a.max_batch, dynamic=a.max_batch > 1)
    except (TypeError, SyntaxError, KeyError):                     # newer Ultralytics: quantize=16 instead of half
        path = m.export(format="engine", imgsz=imgsz, quantize=16 if a.fp16 else 32, device=0, batch=a.max_batch,
                        dynamic=a.max_batch > 1)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, os.path.basename(str(path)))
    if os.path.abspath(str(path)) != os.path.abspath(dst):
        os.replace(str(path), dst)
    print(f"YOLO engine: {dst} (imgsz {imgsz[1]}x{imgsz[0]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("depth")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--size", default="518x294", help="WxH, snapped to multiples of 14")
    p.add_argument("--max-batch", type=int, default=4, help="cameras per frame (engine batch upper bound)")
    p.add_argument("--opt-batch", type=int, default=1)
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--random", action="store_true", help="untrained network (no download): toolchain test")
    p.add_argument("--out", default="weights/live")
    p.set_defaults(fn=cmd_depth)
    p = sub.add_parser("sem")
    p.add_argument("--model", default="nvidia/segformer-b0-finetuned-cityscapes-512-1024")
    p.add_argument("--size", default="512x256", help="WxH the live server feeds it (rt/live.py presets: sem_size)")
    p.add_argument("--max-batch", type=int, default=2, help="cameras segmented per frame (--sem-cams)")
    p.add_argument("--opt-batch", type=int, default=1)
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--random", action="store_true", help="untrained network (no download): toolchain test")
    p.add_argument("--out", default="weights/live")
    p.set_defaults(fn=cmd_sem)
    p = sub.add_parser("yolo")
    p.add_argument("--model", default="yolo11n-seg.pt")
    p.add_argument("--size", default="518x294", help="the depth size: the server segments the same images")
    p.add_argument("--max-batch", type=int, default=1)
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--out", default="weights/live")
    p.set_defaults(fn=cmd_yolo)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
