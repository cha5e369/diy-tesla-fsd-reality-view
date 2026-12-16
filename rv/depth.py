"""Apple Depth Pro 2 wrapper: metric depth for a stream of frames from one camera, with a disk cache.

The model runs on CUDA, then MPS, then CPU. Frames of one camera go through `infer_video` together, so
the depth is temporally consistent per camera (the model attends over a window of frames).
"""
import json
import os
import time

import numpy as np


def pick_device(want=None):
    import torch
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DepthEngine:
    def __init__(self, size="S", device=None, window=16):
        import torch
        from functools import partial

        from depth_pro_2 import DepthPro2
        from depth_pro_2.model import to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.device = pick_device(device)
        prec = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.model = DepthPro2.from_pretrained(f"apple/DepthPro2-{size}", precision=prec)
        self.model.fov = FOVEstimator(prec)
        self.model.fov.load_state_dict(load_file(hf_hub_download("apple/DepthPro2-focal", "model.safetensors")))
        self.model = self.model.to(self.device).eval()
        self.transform = partial(to_normalized_tensor, device=self.device)
        self.window = window
        self.size = size

    def video(self, frames, f_px=None):
        """frames: iterable of RGB uint8 (H, W, 3), all one size. Yields (depth float32 (H, W) m, f_px)."""
        import torch
        gen = (self.transform(f) for f in frames)
        with torch.inference_mode():
            for p in self.model.infer_video(gen, window=self.window, f_px=f_px):
                d = p["depth"]
                f = p.get("focallength_px")
                yield d.float().cpu().numpy(), (float(f) if f is not None else None)


def clean_depth(depth, max_depth=80.0, edge_rel=0.045):
    """Drop sky / far / flying pixels at depth edges. Returns depth with invalid = 0."""
    import cv2
    d = depth.astype(np.float32).copy()
    bad = ~np.isfinite(d) | (d <= 0) | (d > max_depth)
    d[bad] = 0
    # Relative depth jump to any 4-neighbour: pixels on a silhouette edge float between fg and bg.
    pad = np.pad(d, 1, mode="edge")
    jumps = np.maximum.reduce([np.abs(pad[1:-1, 2:] - d), np.abs(pad[1:-1, :-2] - d),
                               np.abs(pad[2:, 1:-1] - d), np.abs(pad[:-2, 1:-1] - d)])
    edge = (jumps > edge_rel * np.maximum(d, 1e-3)) & (d > 0)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    d[edge] = 0
    return d


class DepthCache:
    """Per-camera depth stack (T, h, w) float16 on disk, plus the colour frames at the same size (uint8)."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def paths(self, cam):
        return (os.path.join(self.folder, f"{cam}.depth.npy"), os.path.join(self.folder, f"{cam}.rgb.npy"),
                os.path.join(self.folder, f"{cam}.json"))

    def has(self, cam):
        return all(os.path.exists(p) for p in self.paths(cam))

    def mask_path(self, cam):
        return os.path.join(self.folder, f"{cam}.mask.npy")

    def load_mask(self, cam):
        p = self.mask_path(cam)
        return np.load(p, mmap_mode="r") if os.path.exists(p) else None

    def mask_has_classes(self, cam):
        """True if the cached masks hold YOLO class codes (rv/segment.py), not the older 0/1 masks."""
        from rv.segment import MASK_FORMAT
        p = os.path.join(self.folder, f"{cam}.mask.json")
        if not os.path.exists(p):
            return False
        with open(p) as f:
            return json.load(f).get("format") == MASK_FORMAT

    def build_masks(self, cam, segmenter, frames, log=print):
        """Dynamic-object masks (class codes, see rv/segment.py) at the cache resolution for every cached frame."""
        from rv.segment import CODE_NAMES, MASK_FORMAT
        D, _, meta = self.load(cam)
        t0 = time.time()
        m = segmenter.masks(list(frames), D.shape[1:])
        np.save(self.mask_path(cam), m)
        with open(os.path.join(self.folder, f"{cam}.mask.json"), "w") as f:
            json.dump({"format": MASK_FORMAT, "codes": CODE_NAMES}, f)
        share = {CODE_NAMES[c]: round(float((m == c).mean()) * 100, 2) for c in range(2, len(CODE_NAMES)) if (m == c).any()}
        log(f"  masks {cam}: {len(m)} frames in {time.time() - t0:.1f}s, {(m > 0).mean() * 100:.1f}% dynamic pixels "
            f"{share}")
        return m

    def load(self, cam):
        dp, rp, jp = self.paths(cam)
        with open(jp) as f:
            meta = json.load(f)
        return np.load(dp, mmap_mode="r"), np.load(rp, mmap_mode="r"), meta

    def build(self, cam, engine, frames, f_px=None, keep_every=2, log=print):
        """Run depth over `frames` (RGB uint8 at inference size) and store depth/colour at 1/keep_every size."""
        import cv2
        dp, rp, jp = self.paths(cam)
        frames = list(frames)
        t0 = time.time()
        depths, rgbs, fs = [], [], []
        for i, (d, f) in enumerate(engine.video(frames, f_px=f_px)):
            d = clean_depth(d)
            h, w = d.shape[0] // keep_every, d.shape[1] // keep_every
            depths.append(d[::keep_every, ::keep_every][:h, :w].astype(np.float16))
            rgbs.append(cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA))
            if f is not None:
                fs.append(f)
        dt = time.time() - t0
        np.save(dp, np.stack(depths))
        np.save(rp, np.stack(rgbs))
        meta = {"n": len(depths), "infer_size": list(frames[0].shape[1::-1]), "keep_every": keep_every,
                "f_px_infer": (f_px if f_px is not None else (float(np.median(fs)) if fs else None)),
                "seconds": dt, "fps": len(depths) / max(dt, 1e-6), "model": engine.size, "device": str(engine.device)}
        with open(jp, "w") as f:
            json.dump(meta, f)
        log(f"  depth {cam}: {len(depths)} frames in {dt:.1f}s = {meta['fps']:.1f} fps on {engine.device}")
        return self.load(cam)
