#!/usr/bin/env python3
"""Reality View LIVE: a 3D model of the street from live cameras, built while you drive, viewed in a browser.

  python rt/live.py --cam 0                                  # USB dashcam / webcam (field of view: --hfov)
  python rt/live.py --cam rtsp://192.168.1.20/stream --gst 1 # IP camera, Jetson hardware decoding
  python rt/live.py --cam phone --https 1                    # a phone's camera: open https://HOST:8810/cam on it
  python rt/live.py --config configs/live/rig_3cam.json      # several calibrated cameras around the car
  python rt/live.py --cam synth                              # synthetic street (no camera, no models): try it here
  python rt/live.py --config teslacam.json                   # video files of one drive, in step (tools/video_rig.py)
  python rt/live.py --replay av2:/data/av2/<log>             # a recorded multi-camera drive (av2 | nuscenes | rig)

then open http://HOST:8810/ (any phone, tablet or laptop on the same network; or Chromium on the Jetson itself).

Pipeline (two threads, so the GPU and the CPU work at the same time; at most two frames in flight, and the
cameras always hand over their NEWEST frame, so latency is bounded, never queued up):
  perception  newest frame of every camera -> undistort + resize (OpenCV) -> one batched depth pass (TensorRT /
              ONNX / PyTorch) -> edge-cleaned metric depth -> scale fixed by the camera height -> YOLO masks ->
              semantic classes (SegFormer; some cameras per frame, in turn) -> sky out, lane markings found
  geometry    KLT + PnP odometry on the main camera -> poses of all cameras (motion-compensated to their own
              capture times) -> GPU voxel map with a class per voxel (carve free space, fuse, vote, prune) ->
              moving things tracked as vehicles
  scene       every half second: the street surface, building fronts, walls, fences, poles, traffic signs and
              lights, trees and bushes from the map's classes, with stable identities (rv/live/scene.py)
The web server streams the map in chunks (closest first, coarser when far, only the ones that changed), the street
surface in tiles, the scene's things, the car's pose, vehicles and moving points at every frame; the browser renders
at its own frame rate (rt/live_client.html), as real colours, as classes, or as a clean 3D scene.

Presets (--preset, chosen by the hardware when 'auto'): orin-nano, orin-nx, orin-agx, desktop, cpu; see LIVE.md.
"""
import argparse
import asyncio
import collections
import json
import math
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rv.geom import inv_T  # noqa: E402
from rv.live.camera import (CameraModel, IngestSource, OpenCVSource, PlaybackClock, Rectifier, ReplaySource,  # noqa: E402
                            is_jetson, mount_to_T)
from rv.live.depth import clean_depth, make_backend, snap14  # noqa: E402
from rv.live.odometry import (GroundAnchor, Leveler, RGBDOdometry, RoadPlane, ScaleKeeper,  # noqa: E402
                              T_cam_ego_from_plane, scale_motion)
from rv.live.tracker import LiveTracker  # noqa: E402
from rv.live.scene import SceneBuilder, pack_tile_remove  # noqa: E402
from rv.live.semantics import (SEM, SEM_NAMES, SemanticStage, code_lut, corrupt, make_sem_backend,  # noqa: E402
                               palette_list)
from rv.live.voxelmap import VoxelMap, chunk_coords, reduce_points  # noqa: E402

THREE_VERSION = "0.180.0"
SEM_B0 = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
SEM_B0_HI = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
PRESETS = {
    # depth size (multiple of 14), point stride, voxel, max depth fused, map radius, YOLO weights, YOLO every N
    # frames, carve every N frames, chunk LOD distances; semantic network, its input size, cameras per frame;
    # scene grid cell and radius
    "orin-nano": dict(depth=(392, 224), stride=2, voxel=0.15, max_depth=30.0, radius=60.0, seg="yolo11n-seg",
                      seg_every=2, carve_every=2, lod=(25.0, 45.0), max_kbps=6000,
                      sem=SEM_B0, sem_size=(512, 256), sem_cams=1, scene_cell=0.4, scene_radius=45.0, scene_every=0.7),
    "orin-nx": dict(depth=(518, 294), stride=2, voxel=0.12, max_depth=35.0, radius=70.0, seg="yolo11n-seg",
                    seg_every=1, carve_every=1, lod=(30.0, 55.0), max_kbps=10000,
                    sem=SEM_B0, sem_size=(640, 320), sem_cams=2, scene_cell=0.3, scene_radius=55.0, scene_every=0.5),
    "orin-agx": dict(depth=(518, 294), stride=1, voxel=0.10, max_depth=40.0, radius=80.0, seg="yolo11s-seg",
                     seg_every=1, carve_every=1, lod=(35.0, 60.0), max_kbps=16000,
                     sem=SEM_B0_HI, sem_size=(768, 384), sem_cams=3, scene_cell=0.25, scene_radius=60.0, scene_every=0.5),
    "desktop": dict(depth=(728, 406), stride=1, voxel=0.08, max_depth=45.0, radius=90.0, seg="yolo11m-seg",
                    seg_every=1, carve_every=1, lod=(40.0, 70.0), max_kbps=30000,
                    sem=SEM_B0_HI, sem_size=(1024, 512), sem_cams=8, scene_cell=0.2, scene_radius=70.0, scene_every=0.4),
    "cpu": dict(depth=(266, 154), stride=2, voxel=0.20, max_depth=25.0, radius=50.0, seg=None, seg_every=3,
                carve_every=2, lod=(25.0, 40.0), max_kbps=8000,
                sem=None, sem_size=(512, 256), sem_cams=1, scene_cell=0.4, scene_radius=40.0, scene_every=1.0),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def detect_preset():
    if is_jetson():
        model = ""
        for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
            try:
                model = open(p).read().lower()
                break
            except OSError:
                pass
        if "nano" in model:
            return "orin-nano"
        if "nx" in model:
            return "orin-nx"
        return "orin-agx"
    return "desktop" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------------------- cameras
class LiveCamera:
    """One camera: its source, its model (intrinsics, distortion, mount) and the rectifier to the depth size."""

    def __init__(self, spec, out_size, world=None, clocks=None):
        self.spec = spec
        self.name = spec["name"]
        self.out_size = out_size
        self.mount = spec.get("mount")
        self.T_ego_cam = mount_to_T(**self.mount) if self.mount else None
        if spec.get("T_ego_cam") is not None:                       # a dataset's extrinsics as a 4x4 matrix
            self.T_ego_cam = np.asarray(spec["T_ego_cam"], np.float64)
            self.mount = {"z": float(self.T_ego_cam[2, 3])}
        src = str(spec["source"])
        self.synthetic = src.startswith("synth")
        self.model, self.rect, self.K = None, None, None
        self.last_seq = 0
        clock = (clocks or {}).get(spec.get("sync")) if spec.get("sync") else None
        if spec.get("replay") is not None:                          # a recorded drive's images (rv/sources.py)
            self.synthetic = False
            self.source = ReplaySource(self.name, spec["replay"], clock, speed=spec.get("speed", 1.0),
                                       loop=bool(spec.get("loop")), start=spec.get("start", 0.0))
            if spec.get("K") is not None:
                self.model = CameraModel(spec["K"], spec["size"], name=self.name)
        elif self.synthetic:
            from rv.live.synthetic import SyntheticSource
            if self.T_ego_cam is None:
                self.T_ego_cam = mount_to_T(x=1.9, z=1.4, pitch=4)
            self.source = SyntheticSource(self.name, world, self.T_ego_cam, hfov=spec.get("hfov") or 90.0,
                                          size=out_size, fps=spec.get("fps") or 10.0,
                                          depth_bias=spec.get("depth_bias", 1.0), depth_noise=spec.get("depth_noise", 0.0))
            if getattr(world, "rig", None) is not None:                # one clock for the world's cameras
                world.rig.add(self.source)
            self.model = CameraModel(self.source.K, out_size, name=self.name)
            self.rect, self.K = None, self.source.K.copy()
        elif src in ("phone", "ingest"):
            self.source = IngestSource(self.name)
        else:
            self.source = OpenCVSource(self.name, spec["source"], spec.get("width"), spec.get("height"),
                                       spec.get("fps"), spec.get("fourcc", "MJPG"), bool(spec.get("gst")),
                                       spec.get("codec", "h264"), loop=spec.get("loop", True),
                                       speed=spec.get("speed", 1.0), clock=clock)
        if spec.get("calib"):
            self.model = CameraModel.load(spec["calib"])

    def prepare(self, rgb):
        """Raw frame -> undistorted RGB at the depth size (the model is set from the first frame if needed)."""
        if self.synthetic:
            return rgb
        if self.rect is None:
            h, w = rgb.shape[:2]
            if self.model is None:
                hfov = self.spec.get("hfov") or (68.0 if isinstance(self.source, IngestSource) else 100.0)
                self.model = CameraModel.from_hfov(w, h, hfov, self.name)
                log(f"camera {self.name}: {w}x{h}, no calibration: assuming a {hfov:.0f} deg horizontal field of view "
                    f"(tools/calibrate_camera.py for better geometry)")
            self.rect = Rectifier(self.model, self.out_size, self.spec.get("out_hfov"))
            self.K = self.rect.K.copy()
        return self.rect(rgb)

    def prepare_aux(self, arr, rgb_shape):
        """A frame's ground-truth depth or class map (replayed rig folders) -> the same geometry as prepare()."""
        import cv2
        if self.synthetic or arr is None:
            return arr
        h, w = rgb_shape[:2]
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        return self.rect(arr, nearest=True)


class Item:
    """What perception hands to geometry."""
    __slots__ = ("cams", "frames", "rgb", "depth", "labels", "sem", "sem_conf", "sem_fresh", "t", "scale", "plane",
                 "timing", "t_grab")


class Stage:
    """Per-stage timing, smoothed."""

    def __init__(self):
        self.ms = collections.defaultdict(float)

    def add(self, name, ms):
        self.ms[name] = ms if self.ms[name] == 0 else self.ms[name] * 0.85 + ms * 0.15


# ------------------------------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, a, cams, device):
        self.a, self.cams, self.dev = a, cams, device
        self.size = tuple(a.depth_size)
        self.depth = make_backend(a.depth, device)
        self.seg = None
        if a.seg not in ("none", "gt"):
            from rv.segment import Segmenter
            w, h = self.size
            imgsz = (int(-(-h // 32) * 32), int(-(-w // 32) * 32))
            try:
                self.seg = Segmenter(a.seg, device=str(device) if device.type == "cuda" else "cpu", conf=0.3,
                                     imgsz=imgsz, half=device.type == "cuda" and not a.seg.endswith(".engine"))
                log(f"segmentation: {a.seg} at {imgsz[1]}x{imgsz[0]}")
            except Exception as e:  # noqa: BLE001 - run without masks rather than not at all
                log(f"segmentation disabled ({type(e).__name__}: {e})")
        self.sem_stage = None
        if a.sem not in ("none", "gt"):
            try:
                self.sem_stage = SemanticStage(make_sem_backend(a.sem, device), a.sem_size, a.sem_cams, device,
                                               markings=not a.no_markings)
                log(f"semantic classes: {self.sem_stage.net.label} at {a.sem_size[0]}x{a.sem_size[1]}, "
                    f"{a.sem_cams} camera(s) per frame")
            except Exception as e:  # noqa: BLE001 - run without classes rather than not at all
                log(f"semantic classes disabled ({type(e).__name__}: {e})")
                a.sem = "none"
        self.code_lut = code_lut(device)
        self.sem_dyn = {}                       # camera -> last class-derived moving-things mask (no YOLO)
        self.sem_rng = np.random.default_rng(7)
        self.vmap = VoxelMap(a.voxel, device, radius=a.radius, carve_range=min(30.0, a.max_depth),
                             record=bool(a.record))
        self.scene = SceneBuilder(self.vmap, cell=a.scene_cell, radius=min(a.scene_radius, a.radius)) \
            if a.scene and a.sem != "none" else None
        self.tracker = LiveTracker(radius=a.radius) if a.tracker else None
        self.plane = None                       # RoadPlane of the main camera (made when its K is known)
        self.scale = ScaleKeeper(a.cam_height or (cams[0].T_ego_cam[2, 3] if cams[0].T_ego_cam is not None
                                                  and cams[0].mount and "z" in cams[0].mount else None))
        self.vo = None
        self.leveler = Leveler(a.level)
        self.anchor = GroundAnchor(gain=a.anchor) if a.anchor > 0 else None
        self.T_cam_ego0 = inv_T(cams[0].T_ego_cam) if cams[0].T_ego_cam is not None else None
        self.init_fits = []
        self.q = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.timing = Stage()
        self.hub = None
        self.recorder = Recorder(a.record, self) if a.record else None
        self.n = 0
        self.fps_rate = collections.deque(maxlen=30)
        self.state = {}
        self.poses = collections.deque(maxlen=8)          # (t, T_world_ego)
        self.gt0 = None
        self.last_labels = None
        self.road_rgb = np.array([105, 105, 108], np.float64)
        self.reset_flag = threading.Event()
        self._grid = {}
        clk = {id(getattr(c.source, "clock", None)) for c in cams}
        self.synced = len(cams) > 1 and len(clk) == 1 and getattr(cams[0].source, "clock", None) is not None

    # ---- perception
    def perceive(self):
        a = self.a
        main = self.cams[0]
        frame_i = 0
        while not self.stop.is_set():
            f0 = main.source.slot.wait_newer(main.last_seq, timeout=0.5)
            if f0 is None:
                continue
            t_grab = time.monotonic()
            it = Item()
            it.cams, it.frames, imgs, it.timing, it.t_grab = [], [], [], {}, t_grab
            t0 = time.perf_counter()
            if self.synced:                                  # one recording, one clock: the others' frame of this
                end = time.monotonic() + 0.04                # instant is due now too, give it a moment to arrive
                for cam in self.cams[1:]:
                    while time.monotonic() < end:
                        fr = cam.source.slot.latest()
                        if fr is not None and fr.seq != cam.last_seq and abs(fr.t - f0.t) < 0.005:
                            break
                        time.sleep(0.002)
            for cam in self.cams:
                fr = f0 if cam is main else cam.source.slot.latest()
                if fr is None or (cam is not main and (fr.seq == cam.last_seq or abs(fr.t - f0.t) > a.sync_tol)):
                    continue
                try:
                    img = cam.prepare(fr.rgb())
                except Exception as e:  # noqa: BLE001 - a broken frame from one camera must not stop the rest
                    log(f"camera {cam.name}: bad frame ({e})")
                    continue
                cam.last_seq = fr.seq
                if cam is main:
                    cam.source.taken = fr.seq                            # (a synthetic rig renders the next one)
                it.cams.append(cam)
                it.frames.append(fr)
                imgs.append(img)
            if not it.cams or it.cams[0] is not main:
                continue
            it.timing["rectify"] = (time.perf_counter() - t0) * 1e3
            it.rgb = imgs
            it.t = [fr.t for fr in it.frames]
            # depth, batched over the cameras
            t0 = time.perf_counter()
            if self.depth is None:                                      # ground truth (synthetic, replayed rig)
                d = torch.stack([torch.from_numpy(np.ascontiguousarray(cam.prepare_aux(fr.depth, fr.rgb().shape)))
                                 for cam, fr in zip(it.cams, it.frames)]).to(self.dev)
            else:
                x = torch.from_numpy(np.stack(imgs)).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                d = self.depth(x)
            if a.hood > 0:
                d[:, int(d.shape[1] * (1 - a.hood)):] = 0
            d = clean_depth(d, max_depth=a.max_depth + 10.0)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            it.timing["depth"] = (time.perf_counter() - t0) * 1e3
            # segmentation
            t0 = time.perf_counter()
            labels = None
            if a.seg == "gt":
                if all(fr.labels is not None for fr in it.frames):
                    labels = torch.stack([torch.from_numpy(fr.labels) for fr in it.frames]).to(self.dev)
            elif self.seg is not None:
                fresh = frame_i % max(1, a.seg_every) == 0 or self.last_labels is None or \
                    self.last_labels.shape[0] != len(imgs)
                if fresh:
                    labels = torch.from_numpy(self.seg.masks(imgs, self.size[::-1], batch=len(imgs), dilate=3)).to(self.dev)
                    self.last_labels = labels
                else:                                                    # stale masks: grow them to cover motion
                    lab = self.last_labels
                    grown = F.max_pool2d(lab.float()[:, None], 13, 1, 6)[:, 0]
                    labels = torch.where(lab > 0, lab.float(), grown).byte()
            it.timing["seg"] = (time.perf_counter() - t0) * 1e3
            # semantic classes (some cameras per frame): moving classes join the masks, the sky leaves the depth
            t0 = time.perf_counter()
            labels, d = self._semantics(it, imgs, d, labels)
            it.labels = labels
            it.timing["sem"] = (time.perf_counter() - t0) * 1e3
            # road plane of the main camera on the raw depth -> depth scale
            t0 = time.perf_counter()
            d0 = d[0].float().cpu().numpy()
            dyn0 = labels[0].cpu().numpy() > 0 if labels is not None else None
            if a.plane_road and it.sem is not None and it.sem_fresh[0]:  # fresh classes: fit the plane on the road only
                s0 = it.sem[0].cpu().numpy()
                not_road = (s0 != SEM["road"]) & (s0 != SEM["lane_marking"])
                h0 = s0.shape[0]
                if np.count_nonzero(~not_road[h0 // 2:]) > 800:
                    dyn0 = not_road if dyn0 is None else (dyn0 | not_road)
            if self.plane is None:
                self.plane = RoadPlane(main.K)
            fit = self.plane.fit(d0, dyn0)
            s = self.scale.update(fit[1] if fit else None) if not a.no_scale else 1.0
            it.scale, it.plane = s, fit
            it.depth = d * s
            it.timing["plane"] = (time.perf_counter() - t0) * 1e3
            frame_i += 1
            while not self.stop.is_set():
                try:
                    self.q.put(it, timeout=0.2)                         # back-pressure: geometry sets the pace
                    break
                except queue.Full:
                    continue

    def _semantics(self, it, imgs, d, labels):
        """Fills it.sem / sem_conf / sem_fresh; returns (the moving-things masks with the class-derived ones added,
        the depth with fresh sky pixels zeroed: a depth network gives the sky some distance, no ghost points)."""
        a = self.a
        n = len(imgs)
        it.sem, it.sem_conf, it.sem_fresh = None, None, [False] * n
        if a.sem == "gt":
            if all(fr.sem is not None for fr in it.frames):
                aux = [cam.prepare_aux(fr.sem, fr.rgb().shape) for cam, fr in zip(it.cams, it.frames)]
                if a.sem_noise > 0:
                    aux = [corrupt(x, a.sem_noise, self.sem_rng) for x in aux]
                it.sem = torch.from_numpy(np.stack(aux)).to(self.dev)
                it.sem_conf = torch.ones(it.sem.shape, device=self.dev)
                it.sem_fresh = [True] * n
        elif self.sem_stage is not None:
            idx = self.sem_stage.select(n)
            cls, conf = self.sem_stage([imgs[i] for i in idx])
            it.sem = torch.zeros((n,) + tuple(cls.shape[1:]), dtype=torch.uint8, device=self.dev)
            it.sem_conf = torch.zeros(it.sem.shape, device=self.dev)
            it.sem[idx], it.sem_conf[idx] = cls, conf
            for i in idx:
                it.sem_fresh[i] = True
        if it.sem is None:
            return labels, d
        fresh = torch.tensor(it.sem_fresh, device=self.dev)[:, None, None]
        d = torch.where(fresh & (it.sem == SEM["sky"]), torch.zeros_like(d), d)
        moving = self.code_lut[it.sem.long()]
        if labels is not None and a.seg != "gt":
            labels = torch.where(fresh & (labels == 0), moving, labels)
        for k in range(n):
            if it.sem_fresh[k] and labels is None:
                self.sem_dyn[it.cams[k].name] = moving[k]
        if labels is None and self.sem_dyn:                          # no YOLO: the classes are the masks
            out = []
            for k in range(n):
                m = self.sem_dyn.get(it.cams[k].name)
                if m is None:
                    m = torch.zeros(d.shape[1:], dtype=torch.uint8, device=self.dev)
                elif not it.sem_fresh[k]:                                # stale: grow it to cover the motion
                    grown = F.max_pool2d(m.float()[None, None], 13, 1, 6)[0, 0]
                    m = torch.where(m > 0, m.float(), grown).byte()
                out.append(m)
            labels = torch.stack(out)
        return labels, d

    def _anchor(self, it, T_we):
        """The main camera's road now, in the world -> GroundAnchor's height correction."""
        main = self.cams[0]
        d = it.depth[0]
        h, w = d.shape
        st = 4
        ds = d[::st, ::st]
        ok = (ds > 1.5) & (ds < 20.0)
        road_cls = None
        if it.sem is not None and it.sem_fresh[0]:
            s0 = it.sem[0][::st, ::st]
            ok &= (s0 == SEM["road"]) | (s0 == SEM["lane_marking"])
            road_cls = [SEM["road"], SEM["lane_marking"]]
        else:                                                         # no classes: the lower middle of the image
            band = torch.zeros_like(ok)
            band[ds.shape[0] // 2:, ds.shape[1] // 5: ds.shape[1] * 4 // 5] = True
            ok &= band
            if it.labels is not None:
                ok &= it.labels[0][::st, ::st] == 0
        if int(ok.sum()) < 50:
            return 0.0
        rays = self._rays(main.K, w, h, st)
        pc = (rays * ds[..., None])[ok]
        T = torch.tensor(T_we @ main.T_ego_cam, dtype=torch.float32, device=self.dev)
        pw = pc @ T[:3, :3].T + T[:3, 3]
        return self.anchor.measure(self.vmap, pw, T_we[:3, 3], road_cls)

    # ---- geometry
    def _rays(self, K, w, h, stride):
        key = (tuple(np.round(K.ravel(), 4)), w, h, stride)
        if key not in self._grid:
            v, u = torch.meshgrid(torch.arange(0, h, stride, dtype=torch.float32),
                                  torch.arange(0, w, stride, dtype=torch.float32), indexing="ij")
            r = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
            self._grid[key] = r.to(self.dev)
        return self._grid[key]

    def geometry(self):
        while not self.stop.is_set():
            try:
                it = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._step(it)
            except Exception as e:  # noqa: BLE001 - keep serving; the error shows in the stats
                import traceback
                traceback.print_exc()
                self.state["error"] = f"{type(e).__name__}: {e}"
            if self.reset_flag.is_set():
                self.reset_flag.clear()
                self._reset()
        if self.recorder:
            self.recorder.close()

    def _reset(self):
        log("map reset")
        self.vmap.reset()
        if self.scene:
            self.scene.reset()
        if self.anchor is not None:                                  # the old map's road is no reference now
            self.anchor.ref, self.anchor.ext = None, False
        if self.tracker:
            self.tracker.reset()
        self.vo = None
        self.leveler.reset()
        self.init_fits = []
        self.poses.clear()
        self.gt0 = None
        if self.cams[0].mount is None:
            self.T_cam_ego0 = None

    def _step(self, it):
        a = self.a
        main = self.cams[0]
        t_main = it.t[0]
        tm = {}
        # ---- ego motion
        t0 = time.perf_counter()
        gray = cv2.cvtColor(it.rgb[0], cv2.COLOR_RGB2GRAY)
        dep0 = it.depth[0].cpu().numpy()
        lab0 = it.labels[0].cpu().numpy() if it.labels is not None else None
        if self.T_cam_ego0 is None:                                   # single camera: the road plane sets the mount
            if it.plane is not None:
                self.init_fits.append(it.plane)
            if len(self.init_fits) < a.init_frames:
                self.state.update(status=f"initialising: road plane {len(self.init_fits)}/{a.init_frames}")
                self._publish(it, None, [], None, tm)
                return
            n = np.median(np.array([f[0] for f in self.init_fits]), 0)
            hs = [f[1] for f in self.init_fits]
            h = a.cam_height or float(np.median(hs)) * it.scale
            self.T_cam_ego0 = T_cam_ego_from_plane(n, h, a.rear_axle)
            main.T_ego_cam = inv_T(self.T_cam_ego0)
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, -n[2]))))
            log(f"mount from the road plane: camera {h:.2f} m above the road, pitched {pitch:.1f} deg down")
        if self.vo is None:
            self.vo = RGBDOdometry(main.K, hood=a.hood)
        T_c0_c, info = self.vo.track(gray, dep0, t_main, lab0)
        T_ego_cam = main.T_ego_cam
        T_we = self.leveler.apply(T_ego_cam @ T_c0_c @ self.T_cam_ego0, it.plane[0] if it.plane else None,
                                  T_ego_cam[:3, :3])
        if self.anchor is not None and self.n > a.init_frames:      # vertical drift against the map's road
            dz = self._anchor(it, T_we)
            if dz:
                M = np.eye(4)
                M[2, 3] = dz
                self.leveler.O = M @ self.leveler.O
                T_we = M @ T_we
        tm["vo"] = (time.perf_counter() - t0) * 1e3
        prev = self.poses[-1] if self.poses else None
        self.poses.append((t_main, T_we))
        vel_rel, dt_prev = None, None
        if prev is not None and t_main > prev[0]:
            dt_prev = t_main - prev[0]
            vel_rel = inv_T(prev[1]) @ T_we                         # ego motion over dt_prev (ego frame)
        # ---- fuse every camera's points
        t0 = time.perf_counter()
        P, C, Wc, views, DP, DC, DL, S, SC = [], [], [], [], [], [], [], [], []
        stride = a.stride
        for k, cam in enumerate(it.cams):
            if cam.T_ego_cam is None:
                continue
            T_we_k = T_we
            dtk = it.t[k] - t_main
            if vel_rel is not None and abs(dtk) > 1e-3:              # its own capture time (moving car)
                T_we_k = T_we @ scale_motion(vel_rel, dtk / dt_prev)
            T_wc = T_we_k @ cam.T_ego_cam
            Tt = torch.tensor(T_wc, dtype=torch.float32, device=self.dev)
            d = it.depth[k]
            h, w = d.shape
            rays = self._rays(cam.K, w, h, stride)
            ds = d[::stride, ::stride]
            col = torch.from_numpy(it.rgb[k][::stride, ::stride].reshape(-1, 3)).to(self.dev)
            pts = (rays * ds[..., None]).reshape(-1, 3)
            dv = ds.reshape(-1)
            ok = dv > 0
            far = dv > a.max_depth
            if it.labels is not None:
                lab = it.labels[k][::stride, ::stride].reshape(-1)
                dyn = ok & (lab > 0) & (dv < a.max_depth)
                stat = ok & (lab == 0) & ~far
                if dyn.any():
                    DP.append(pts[dyn] @ Tt[:3, :3].T + Tt[:3, 3])
                    DC.append(col[dyn])
                    DL.append(lab[dyn])
            else:
                stat = ok & ~far
            pw = pts[stat] @ Tt[:3, :3].T + Tt[:3, 3]
            P.append(pw)
            C.append(col[stat])
            Wc.append((a.conf_dist / dv[stat]).clamp(0.2, 1.0))
            if it.sem is not None:
                if it.sem_fresh[k]:
                    S.append(it.sem[k][::stride, ::stride].reshape(-1)[stat])
                    SC.append(it.sem_conf[k][::stride, ::stride].reshape(-1)[stat])
                else:                                                     # no fresh classes: no vote
                    S.append(torch.zeros(pw.shape[0], dtype=torch.uint8, device=self.dev))
                    SC.append(torch.zeros(pw.shape[0], device=self.dev))
            if self.n % max(1, a.carve_every) == 0:
                views.append((torch.linalg.inv(Tt), torch.tensor(cam.K, dtype=torch.float32, device=self.dev), d, Tt[:3, 3]))
        ego_xy = torch.tensor(T_we[:2, 3], dtype=torch.float32, device=self.dev)
        if P:
            self.vmap.integrate(torch.cat(P), torch.cat(C), torch.cat(Wc), t_main, views, ego_xy,
                                sem=torch.cat(S) if S else None, sem_conf=torch.cat(SC) if SC else None)
        tm["fuse"] = (time.perf_counter() - t0) * 1e3
        # ---- moving things
        t0 = time.perf_counter()
        tracks, dyn, dyn_all = [], None, None
        if DP:
            xyz, rgb, lab = reduce_points(torch.cat(DP), torch.cat(DC), 0.1, torch.cat(DL))
            xyz_n, rgb_n, lab_n = xyz.cpu().numpy().astype(np.float64), rgb.cpu().numpy(), lab.cpu().numpy()
            dyn_all = (xyz_n.astype(np.float32), rgb_n, lab_n)       # recorded whole: offline tracking redoes it
            if self.tracker is not None:
                tracks, rest = self.tracker.update(t_main, xyz_n, rgb_n, lab_n, float(T_we[2, 3]), T_we[:2, 3])
                xyz_n, rgb_n, lab_n = xyz_n[rest], rgb_n[rest], lab_n[rest]
            dyn = (xyz_n.astype(np.float32), rgb_n, lab_n)
        elif self.tracker is not None:
            tracks, _ = self.tracker.update(t_main, np.zeros((0, 3)), np.zeros((0, 3), np.uint8), None,
                                            float(T_we[2, 3]), T_we[:2, 3])
        tm["track"] = (time.perf_counter() - t0) * 1e3
        # road colour (the ground in front of the car) for the client's ground plane
        h, w = it.rgb[0].shape[:2]
        patch = it.rgb[0][int(h * 0.78):int(h * (0.92 - a.hood)), int(w * 0.38):int(w * 0.62)]
        if patch.size:
            self.road_rgb = 0.95 * self.road_rgb + 0.05 * np.median(patch.reshape(-1, 3), 0)
        if self.recorder:
            self.recorder.frame(it, T_we, dyn_all)
        self.state.update(status="live", vo=info["status"], inliers=info.get("inliers", 0))
        self._publish(it, T_we, tracks, dyn, tm, vel_rel, dt_prev)

    def _publish(self, it, T_we, tracks, dyn, tm, vel_rel=None, dt_prev=None):
        now = time.monotonic()
        self.n += 1
        self.fps_rate.append(now)
        for k, v in list(it.timing.items()) + list(tm.items()):
            self.timing.add(k, v)
        self.timing.add("total", (now - it.t_grab) * 1e3)
        fps = (len(self.fps_rate) - 1) / max(self.fps_rate[-1] - self.fps_rate[0], 1e-6) if len(self.fps_rate) > 1 else 0
        speed, yaw_rate, path = 0.0, 0.0, []
        if vel_rel is not None:
            speed = float(np.linalg.norm(vel_rel[:2, 3])) / dt_prev
            yaw_rate = math.atan2(vel_rel[1, 0], vel_rel[0, 0]) / dt_prev
            self.state["speed_f"] = self.state.get("speed_f", speed) * 0.7 + speed * 0.3
            self.state["yaw_f"] = self.state.get("yaw_f", yaw_rate) * 0.7 + yaw_rate * 0.3
        sp, yr = self.state.get("speed_f", 0.0), self.state.get("yaw_f", 0.0)
        if T_we is not None:
            x, y, yaw = T_we[0, 3], T_we[1, 3], math.atan2(T_we[1, 0], T_we[0, 0])
            for k in range(13):                                   # predicted path: 3 s, constant turn rate
                path.append([round(x, 2), round(y, 2)])
                for _ in range(5):
                    x += sp * 0.05 * math.cos(yaw)
                    y += sp * 0.05 * math.sin(yaw)
                    yaw += yr * 0.05
        gt_err = None
        f0 = it.frames[0]
        if T_we is not None and f0.gt_pose is not None:            # synthetic: distance to the true pose
            if self.gt0 is None:
                self.gt0 = f0.gt_pose @ inv_T(T_we)
            gt_err = float(np.linalg.norm((self.gt0 @ T_we)[:3, 3] - f0.gt_pose[:3, 3]))
        st = {
            "type": "frame", "seq": self.n, "t": round(it.t[0], 4), "tw": time.time(),
            "T": None if T_we is None else [round(float(v), 5) for v in T_we[:3].ravel()],
            "ground": None if T_we is None else round(float(T_we[2, 3]), 3),
            "speed": round(sp, 2), "yaw_rate": round(yr, 4), "path": path, "tracks": tracks,
            "road": [int(v) for v in self.road_rgb],
            "status": self.state.get("status"), "vo": self.state.get("vo"), "inliers": self.state.get("inliers"),
            "scale": round(it.scale, 4), "fps": round(fps, 1),
            "latency_ms": round((now - it.t[0]) * 1e3, 1),
            "ms": {k: round(v, 1) for k, v in self.timing.ms.items()},
            "map": {"voxels": len(self.vmap), "chunks": len(self.vmap.versions), "fuse_ms": round(self.vmap.stats["ms"], 1)},
            "sem_cams": [c.name for c, f in zip(it.cams, it.sem_fresh) if f] if it.sem is not None else [],
            "sync_ms": round(max(abs(t - it.t[0]) for t in it.t) * 1e3, 1),           # spread of the cameras' times
            "cams": [c.source.stats() for c in self.cams],
            "gt_err_m": None if gt_err is None else round(gt_err, 3),
            # synthetic: true pose x inverse(estimate) NOW: maps the drifted map frame near the car to the truth
            "gt_align": None if T_we is None or f0.gt_pose is None else
            [round(float(v), 6) for v in (f0.gt_pose @ inv_T(T_we))[:3].ravel()],
            "error": self.state.get("error"),
        }
        preview = None
        if self.hub is not None and self.hub.want_preview() and self.n % self.a.preview_every == 0:
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(it.rgb[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
            preview = jpg.tobytes() if ok else None
        self.last_state = st
        if self.hub is not None:
            self.hub.publish(st, dyn, preview)

    def scene_loop(self):
        """Rebuilds the structured scene every scene_every seconds from the map around the car."""
        nxt = time.monotonic()
        while not self.stop.is_set():
            nxt += self.a.scene_every
            time.sleep(max(0.0, nxt - time.monotonic()))
            nxt = max(nxt, time.monotonic())
            st = getattr(self, "last_state", None)
            if not st or st.get("T") is None:
                continue
            T = st["T"]
            try:
                sc = self.scene.build((T[3], T[7]), float(T[11]), st["t"])
            except Exception as e:  # noqa: BLE001 - the map keeps streaming without the scene
                import traceback
                traceback.print_exc()
                self.state["error"] = f"scene: {type(e).__name__}: {e}"
                continue
            self.timing.add("scene", sc["ms"])
            if self.anchor is not None and self.scene.road_ref is not None:   # the anchor's road reference
                self.anchor.set_reference(*self.scene.road_ref)
            if self.hub is not None:
                self.hub.publish_scene(sc)

    def start(self):
        for c in self.cams:
            c.source.start()
        self.t_perc = threading.Thread(target=self.perceive, name="perception", daemon=True)
        self.t_geo = threading.Thread(target=self.geometry, name="geometry", daemon=True)
        self.t_perc.start()
        self.t_geo.start()
        if self.scene is not None:
            self.t_scene = threading.Thread(target=self.scene_loop, name="scene", daemon=True)
            self.t_scene.start()

    def shutdown(self):
        self.stop.set()
        for c in self.cams:
            c.source.stop()
        self.t_geo.join(timeout=5)


# ------------------------------------------------------------------------------------------------- recording
class Recorder:
    """--record DIR: the drive as a scene bundle (run.py --bundle format): timeline + moving points per frame +
    front photos while driving, the static map at the end. tools/track_objects.py, tools/export_web3d.py and
    viewer3d.html then work on it like on a reconstructed Argoverse drive."""

    def __init__(self, folder, pipe):
        self.dir, self.pipe = folder, pipe
        for sub in ("objects", "front"):
            os.makedirs(os.path.join(folder, sub), exist_ok=True)
        self.frames = []
        self.k = 0

    def frame(self, it, T_we, dyn):
        k = self.k
        self.k += 1
        ob = None
        if dyn is not None and len(dyn[0]):
            ob = f"objects/f{k:05d}.npz"
            np.savez(os.path.join(self.dir, ob), xyz=dyn[0], rgb=dyn[1], cls=dyn[2])
        fr = f"front/f{k:05d}.jpg"
        cv2.imwrite(os.path.join(self.dir, fr), cv2.cvtColor(it.rgb[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.frames.append({"t": float(it.t[0]), "T_we": T_we.tolist(), "ground": float(T_we[2, 3]), "objects": ob,
                            "front": fr})

    def close(self):
        if not self.frames:
            return
        t0 = self.frames[0]["t"]
        for f in self.frames:
            f["t"] = round(f["t"] - t0, 4)
        xyz, rgb, w, sem = self.pipe.vmap.snapshot()
        v = self.pipe.vmap.voxel
        np.savez(os.path.join(self.dir, "static.npz"), xyz=xyz, rgb=rgb, w=w, sem=sem, sigma=np.float32(v * 0.7),
                 voxel=np.float32(v))
        sc = self.pipe.scene.scene if self.pipe.scene is not None else None
        if sc is not None:
            json.dump({"classes": list(SEM_NAMES), **sc}, open(os.path.join(self.dir, "scene.json"), "w"))
        span = max(self.frames[-1]["t"], 1e-3)
        json.dump({"title": "Reality View LIVE recording", "fps": len(self.frames) / span, "voxel": v,
                   "sigma": v * 0.7, "obj_voxel": 0.1, "obj_sigma": 0.07,
                   "car": {"length": 4.65, "width": 1.9, "height": 1.47, "rear_overhang": 1.0}, "frames": self.frames},
                  open(os.path.join(self.dir, "timeline.json"), "w"))
        log(f"recording: {len(self.frames)} frames, {len(xyz):,} static voxels -> {self.dir}")


# ------------------------------------------------------------------------------------------------- streaming
MSG_CHUNK, MSG_REMOVE, MSG_DYN, MSG_PREVIEW = 1, 2, 3, 4          # 5, 6: ground tiles (rv/live/scene.py)
FLAG_CLASSES = 1


def pack_chunk(cid, lod, voxel, q, c, sm=None):
    """Chunk: header, n x 3 u16 mm, n x 3 u8 RGB and, with flag 1, n u8 semantic classes."""
    cx, cy, cz = chunk_coords(cid)
    flags = FLAG_CLASSES if sm is not None else 0
    head = struct.pack("<BBHiiiIf", MSG_CHUNK, lod, flags, cx, cy, cz, len(q), voxel * (1 << lod))
    return head + q.astype("<u2").tobytes() + c.tobytes() + (sm.astype(np.uint8).tobytes() if sm is not None else b"")


def pack_remove(cid):
    cx, cy, cz = chunk_coords(cid)
    return struct.pack("<BBHiii", MSG_REMOVE, 0, 0, cx, cy, cz)


def pack_dyn(xyz, rgb):
    if xyz is None or not len(xyz):
        return struct.pack("<BBHIfff", MSG_DYN, 0, 0, 0, 0, 0, 0)
    o = xyz.mean(0)
    q = np.clip(np.round((xyz - o) * 100), -32767, 32767).astype("<i2")
    return struct.pack("<BBHIfff", MSG_DYN, 0, 0, len(xyz), *o.astype(np.float32)) + q.tobytes() + rgb.tobytes()


class ViewClient:
    def __init__(self, ws, peer):
        self.ws, self.peer = ws, peer
        self.sent = {}                      # chunk id -> (version, lod) the client holds
        self.tiles = {}                     # ground tile -> version the client holds
        self.preview = False
        self.state = self.dyn = self.prev_jpg = self.scene = None
        self.event = asyncio.Event()
        self.bytes = 0
        self.rate = collections.deque(maxlen=50)


class Hub:
    def __init__(self, pipe, a):
        self.pipe, self.a = pipe, a
        self.clients = set()
        self.loop = None
        self.cache = collections.OrderedDict()
        self.cache_lock = threading.Lock()
        self.vmap = pipe.vmap
        self.preview_wanted = False                # read by the geometry thread: a plain flag, set on this loop

    def want_preview(self):
        return self.preview_wanted

    def update_flags(self):
        self.preview_wanted = any(c.preview for c in self.clients)

    def publish(self, st, dyn, preview):
        if self.loop is not None and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self._on_state, st, dyn, preview)
            except RuntimeError:                      # the server is shutting down
                pass

    def publish_scene(self, sc):
        if self.loop is not None and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self._on_scene, json.dumps(sc))
            except RuntimeError:
                pass

    def _on_scene(self, msg):
        for c in self.clients:
            c.scene = msg
            c.event.set()

    def _on_state(self, st, dyn, preview):
        dmsg = pack_dyn(dyn[0], dyn[1]) if dyn is not None else pack_dyn(None, None)
        for c in self.clients:
            c.state, c.dyn = st, dmsg
            if preview is not None:
                c.prev_jpg = preview
            c.event.set()

    def payload(self, cid, ver, lod):
        """Packed chunk (shared by all viewers: built once per chunk version and LOD), None if it is empty."""
        key = (cid, ver, lod)
        with self.cache_lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        q, c, sm = self.vmap.chunk_points(cid, lod)
        b = pack_chunk(cid, lod, self.vmap.voxel, q, c, sm if self.a.sem != "none" else None) if len(q) else None
        with self.cache_lock:
            self.cache[key] = b
            while len(self.cache) > self.a.chunk_cache:
                self.cache.popitem(last=False)
        return b

    async def serve(self, ws, c):
        loop = asyncio.get_running_loop()
        budget_per_s = self.a.max_kbps * 1000 / 8
        last_tick = time.monotonic()
        allowance = budget_per_s * 0.5
        hello = {"type": "hello", "voxel": self.vmap.voxel, "chunk": self.vmap.chunk_size, "radius": self.a.radius,
                 "cams": [cm.name for cm in self.pipe.cams], "car": {"length": 4.65, "width": 1.9, "rear_overhang": 1.0},
                 "three": THREE_VERSION, "preset": self.a.preset, "classes": list(SEM_NAMES),
                 "palette": palette_list(), "sem": self.a.sem != "none", "scene": self.pipe.scene is not None,
                 "scene_cell": self.a.scene_cell}
        await ws.send_str(json.dumps(hello))
        while not ws.closed:
            try:
                await asyncio.wait_for(c.event.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                pass
            c.event.clear()
            now = time.monotonic()
            allowance = min(budget_per_s, allowance + (now - last_tick) * budget_per_s)
            last_tick = now
            st, c.state = c.state, None
            if st is not None:
                await ws.send_str(json.dumps(st))
                if c.dyn is not None:
                    dm, c.dyn = c.dyn, None
                    await ws.send_bytes(dm)
                    allowance -= len(dm)
            if c.preview and c.prev_jpg is not None:
                jp, c.prev_jpg = c.prev_jpg, None
                await ws.send_bytes(struct.pack("<BBH", MSG_PREVIEW, 0, 0) + jp)
                allowance -= len(jp)
            if c.scene is not None:
                sm, c.scene = c.scene, None
                await ws.send_str(sm)
                allowance -= len(sm)
            last = self.pipe.last_state if hasattr(self.pipe, "last_state") else None
            if last is None or last.get("T") is None or allowance <= 0:
                continue
            ex, ey = last["T"][3], last["T"][7]
            fx, fy = last["T"][0], last["T"][4]                      # the car's forward axis
            ax, ay = ex + fx * self.a.lookahead, ey + fy * self.a.lookahead   # what matters most: the road ahead
            if self.pipe.scene is not None:                          # street tiles first: few, small, only changed
                allowance = await self._send_tiles(ws, c, ax, ay, allowance, budget_per_s * 0.25)
            with self.vmap.lock:
                vers = dict(self.vmap.versions)
            size = self.vmap.chunk_size
            half = size / 2
            todo = []
            for cid, ver in vers.items():
                cx, cy, cz = chunk_coords(cid)
                mx, my = cx * size + half, cy * size + half
                dist = math.hypot(mx - ex, my - ey)
                held = c.sent.get(cid)
                if dist > self.a.radius + half:
                    if held is not None:
                        todo.append((-1.0, cid, None, None))         # out of range: tell the client to drop it
                    continue
                lod = 0 if dist < self.a.lod[0] else (1 if dist < self.a.lod[1] else 2)
                prio = math.hypot(mx - ax, my - ay)
                if held is None:
                    todo.append((prio, cid, ver, lod))
                elif held[0] != ver or held[1] != lod:
                    age = now - held[2]
                    # a chunk the client has is refreshed at most every ~0.4 s near the road ahead, less often far
                    # away or behind: every chunk in view changes every frame, and new ground must not wait
                    if lod != held[1] or age > 0.35 + 0.02 * prio:
                        todo.append((1000.0 + prio - 20.0 * min(age, 10.0), cid, ver, lod))
            todo.sort(key=lambda x: x[0])
            for prio, cid, ver, lod in todo:
                if allowance <= 0 or ws.closed:
                    break
                if ver is None:
                    await ws.send_bytes(pack_remove(cid))
                    c.sent.pop(cid, None)
                    continue
                b = await loop.run_in_executor(None, self.payload, cid, ver, lod)
                if b is None:
                    if cid in c.sent:
                        await ws.send_bytes(pack_remove(cid))
                    c.sent[cid] = (ver, lod, now)
                    continue
                await ws.send_bytes(b)
                c.sent[cid] = (ver, lod, now)
                c.bytes += len(b)
                allowance -= len(b)
            for cid in [k for k in c.sent if k not in vers]:          # chunks the map dropped entirely
                await ws.send_bytes(pack_remove(cid))
                c.sent.pop(cid, None)

    async def _send_tiles(self, ws, c, ax, ay, allowance, cap):
        """Street tiles the client lacks or holds in an older version, nearest to the road ahead first, at most
        `cap` bytes per call (the map's chunks get the rest of the budget)."""
        sb = self.pipe.scene
        with sb.lock:
            tiles = {k: (v["ver"], v["payload"]) for k, v in sb.tiles.items()}
            removed = list(sb.removed)
        tm = sb.cell * 32
        todo = sorted(((math.hypot((k[0] + 0.5) * tm - ax, (k[1] + 0.5) * tm - ay), k) for k, (ver, _) in tiles.items()
                       if c.tiles.get(k) != ver), key=lambda x: x[0])
        spent = 0
        for _, k in todo:
            if allowance <= 0 or spent > cap or ws.closed:
                break
            ver, payload = tiles[k]
            await ws.send_bytes(payload)
            c.tiles[k] = ver
            allowance -= len(payload)
            spent += len(payload)
        for k in removed:
            if k in c.tiles and k not in tiles:
                await ws.send_bytes(pack_tile_remove(*k))
                c.tiles.pop(k, None)
        return allowance


def self_signed_cert(folder):
    """A self-signed certificate for HTTPS (phones only give a web page their camera over HTTPS)."""
    os.makedirs(folder, exist_ok=True)
    crt, key = os.path.join(folder, "cert.pem"), os.path.join(folder, "key.pem")
    if not (os.path.exists(crt) and os.path.exists(key)):
        ips = {"127.0.0.1"}
        try:
            ips.add(local_ip())
        except OSError:
            pass
        san = ",".join(f"IP:{ip}" for ip in sorted(ips)) + ",DNS:localhost"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", crt,
                        "-days", "825", "-subj", "/CN=reality-view-live", "-addext", f"subjectAltName={san}"],
                       check=True, capture_output=True)
        log(f"self-signed certificate for {san} -> {crt} (the browser asks to accept it once)")
    return crt, key


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    finally:
        s.close()


def run_server(a, pipe):
    from aiohttp import WSMsgType, web
    hub = Hub(pipe, a)
    pipe.hub = hub
    rt = os.path.join(ROOT, "rt")
    vendor = os.path.join(ROOT, "vendor")

    async def page(name):
        return web.FileResponse(os.path.join(rt, name), headers={"Cache-Control": "no-cache"})

    async def index(_):
        return await page("live_client.html")

    async def campage(_):
        return await page("cam.html")

    async def vendor_file(req):
        rel = req.match_info["path"]
        p = os.path.normpath(os.path.join(vendor, rel))
        if p.startswith(vendor + os.sep) and os.path.isfile(p):
            return web.FileResponse(p, headers={"Cache-Control": "max-age=86400"})
        if rel.startswith("three/"):                                # not vendored (scripts/fetch_vendor.sh): CDN
            raise web.HTTPFound(f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/{rel[6:]}")
        raise web.HTTPNotFound()

    async def api_state(_):
        st = dict(getattr(pipe, "last_state", {}) or {})
        st.pop("path", None)
        st["clients"] = len(hub.clients)
        return web.json_response(st)

    async def ws_view(req):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 20, compress=False)
        await ws.prepare(req)
        c = ViewClient(ws, req.remote)
        hub.clients.add(c)
        log(f"viewer connected: {req.remote} ({len(hub.clients)} total)")
        task = asyncio.ensure_future(hub.serve(ws, c))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if m.get("type") == "hello":
                        c.preview = bool(m.get("preview"))
                    elif m.get("type") == "preview":
                        c.preview = bool(m.get("on"))
                    elif m.get("type") == "reset":
                        pipe.reset_flag.set()
                    elif m.get("type") == "resend":
                        c.sent.clear()
                        c.tiles.clear()
                    hub.update_flags()
        finally:
            task.cancel()
            hub.clients.discard(c)
            hub.update_flags()
            log(f"viewer left: {req.remote}")
        return ws

    async def ws_ingest(req):
        name = req.match_info["name"]
        cam = next((c for c in pipe.cams if c.name == name and isinstance(c.source, IngestSource)), None)
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=8 << 20, compress=False)
        await ws.prepare(req)
        if cam is None:
            names = [c.name for c in pipe.cams if isinstance(c.source, IngestSource)]
            await ws.send_str(json.dumps({"type": "error", "msg": f"no phone camera '{name}' (configured: {names})"}))
            await ws.close()
            return ws
        cam.source.clients += 1
        log(f"phone camera '{name}' connected from {req.remote}")
        await ws.send_str(json.dumps({"type": "ok", "name": name}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY and len(msg.data) > 8:
                    cam.source.push(msg.data[8:], time.monotonic())
                    if cam.source.n_in % 30 == 0:
                        await ws.send_str(json.dumps({"type": "stats", "fps": round(cam.source._rate.fps(), 1),
                                                      "used_fps": getattr(pipe, "last_state", {}).get("fps")}))
        finally:
            cam.source.clients -= 1
            log(f"phone camera '{name}' disconnected")
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/cam", campage)
    app.router.add_get("/vendor/{path:.+}", vendor_file)
    app.router.add_static("/assets/", os.path.join(ROOT, "assets"))
    app.router.add_get("/api/state", api_state)
    app.router.add_get("/ws/view", ws_view)
    app.router.add_get("/ws/ingest/{name}", ws_ingest)

    async def on_start(_):
        hub.loop = asyncio.get_running_loop()
    app.on_startup.append(on_start)
    ssl_ctx = None
    if a.https:
        import ssl
        crt, key = (a.cert, a.key) if a.cert else self_signed_cert(os.path.expanduser("~/.cache/reality-view-live"))
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(crt, key)
    scheme = "https" if ssl_ctx else "http"
    try:
        ip = local_ip()
    except OSError:
        ip = "127.0.0.1"
    log(f"open {scheme}://{ip}:{a.port}/  (phone camera page: {scheme}://{ip}:{a.port}/cam)")
    web.run_app(app, host=a.host, port=a.port, ssl_context=ssl_ctx, print=None, handle_signals=True)


# ------------------------------------------------------------------------------------------------- config
def replay_specs(a):
    """--replay KIND:PATH[:SCENE] -> camera specs playing a recorded drive (rv/sources.py loaders), all on one
    PlaybackClock, each with its calibration (K at the file size) and extrinsics (T_ego_cam)."""
    from rv import sources
    kind, _, rest = a.replay.partition(":")
    if kind == "av2":
        sc = sources.load_av2(rest, every=a.replay_every)
    elif kind == "nuscenes":
        root, _, name = rest.rpartition(":")
        sc = sources.load_nuscenes(root, name)
    elif kind == "rig":
        sc = sources.load_rig(rest, every=a.replay_every)
    else:
        raise SystemExit(f"--replay: unknown kind {kind!r} (av2:LOG_DIR | nuscenes:ROOT:SCENE | rig:DIR)")
    cams = sc.cams if not a.replay_cams else [c for c in a.replay_cams.split(",")]
    specs = []
    for c in cams:
        fr = sc.frames[c]
        img = cv2.imread(fr[0].path, cv2.IMREAD_UNCHANGED)          # K is at the file's size, per camera (Argoverse
        if img is None:                                              # 2's front camera is portrait, the rest not)
            raise SystemExit(f"--replay: cannot read {fr[0].path}")
        size = [int(img.shape[1]), int(img.shape[0])]
        specs.append({"name": c, "source": f"replay:{c}", "replay": fr, "K": fr[0].K.tolist(), "size": size,
                      "T_ego_cam": fr[0].T_ego_cam.tolist(), "sync": "replay", "speed": a.replay_speed,
                      "loop": a.replay_loop, "start": a.replay_start})
    log(f"replay {sc.name}: {len(cams)} cameras, {len(sc.frames[cams[0]])} frames of {cams[0]}, "
        f"{sc.frames[cams[0]][-1].t:.1f} s")
    return specs


def camera_specs(a):
    if a.replay:
        return replay_specs(a)
    if a.config:
        cfg = json.load(open(a.config))
        specs = cfg["cameras"]
        for k in ("cam_height", "hood"):
            if cfg.get(k) is not None and getattr(a, k) in (None, 0, 0.0):
                setattr(a, k, cfg[k])
    else:
        specs = []
        for i, s in enumerate(a.cam or ["synth"]):
            name, src = (s.split("=", 1) if "=" in s and not s.startswith(("rtsp", "http", "gst:")) else
                         (("phone" if s in ("phone", "ingest") else ("front" if i == 0 else f"cam{i}")), s))
            mount = None
            if src.startswith("synth"):
                side = src.split(":", 1)[1] if ":" in src else "front"
                mount = {"front": dict(x=1.9, z=1.4, pitch=4), "left": dict(x=1.2, y=0.9, z=1.3, yaw=90, pitch=8),
                         "right": dict(x=1.2, y=-0.9, z=1.3, yaw=-90, pitch=8),
                         "rear": dict(x=-0.9, z=1.2, yaw=180, pitch=6)}[side]
                name = side if i else "front"
            specs.append({"name": name, "source": src, "hfov": a.hfov, "calib": a.calib if i == 0 else None,
                          "width": a.width, "height": a.height, "fps": a.fps, "gst": a.gst, "mount": mount})
    for s in specs:
        s.setdefault("name", str(s["source"]))
        if str(s["source"]).startswith("synth"):
            s.setdefault("hfov", 90.0)
            if a.synth_bias:
                s["depth_bias"], s["depth_noise"] = a.synth_bias, a.synth_noise
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", action="append", help="camera (repeatable): 0 | /dev/video0 | csi:0 | rtsp://... | "
                    "file.mp4 | phone | synth[:left|right|rear]; NAME=SOURCE names it; the first one drives the odometry")
    ap.add_argument("--config", help="JSON rig file (configs/live/*.json): cameras, calibration, mounts")
    ap.add_argument("--hfov", type=float, default=None, help="horizontal field of view (deg) of an uncalibrated camera")
    ap.add_argument("--calib", default=None, help="calibration JSON of the first camera (tools/calibrate_camera.py)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=None, help="camera frame rate to ask for (synthetic: 10)")
    ap.add_argument("--gst", type=int, default=0, help="Jetson GStreamer hardware decoding for the cameras")
    ap.add_argument("--cam-height", type=float, default=None, help="metres from the road to the main camera: makes "
                    "the depth (and so the whole map) metric; measure it once")
    ap.add_argument("--hood", type=float, default=0.0, help="bottom share of the main image showing the hood (ignored)")
    ap.add_argument("--preset", default="auto", choices=["auto"] + list(PRESETS))
    ap.add_argument("--depth", default="auto", help="auto | trt:PATH | onnx:PATH | hf[:MODEL] | depthpro[:S] | gt")
    ap.add_argument("--depth-size", default=None, help="WxH for the depth network (multiple of 14); preset default")
    ap.add_argument("--seg", default="auto", help="auto | none | gt | YOLO weights (.pt or .engine)")
    ap.add_argument("--seg-every", type=int, default=None)
    ap.add_argument("--sem", default="auto", help="semantic classes: auto | none | gt | hf[:MODEL] | hf-random | "
                    "onnx:PATH | trt:PATH (rv/live/semantics.py)")
    ap.add_argument("--sem-size", default=None, help="WxH the semantic network sees (multiple of 32); preset default")
    ap.add_argument("--sem-cams", type=int, default=None, help="cameras segmented per frame (in turn); preset default")
    ap.add_argument("--no-markings", action="store_true", help="do not look for lane markings on the road")
    ap.add_argument("--sem-noise", type=float, default=0.0, help="synthetic / gt classes: share of wrong patches "
                    "(tests the map's vote, rv/live/semantics.corrupt)")
    ap.add_argument("--plane-road", type=int, default=1, help="fit the road plane (depth scale, levelling) on road "
                    "pixels only when the main camera has fresh classes")
    ap.add_argument("--scene", type=int, default=1, help="build the structured scene (needs classes)")
    ap.add_argument("--scene-every", type=float, default=None, help="seconds between scene rebuilds; preset default")
    ap.add_argument("--scene-cell", type=float, default=None, help="metres per cell of the scene's ground grid")
    ap.add_argument("--scene-radius", type=float, default=None, help="metres around the car the scene covers")
    ap.add_argument("--replay", default="", help="play a recorded multi-camera drive as live cameras: "
                    "av2:LOG_DIR | nuscenes:ROOT:SCENE | rig:DIR (rv/sources.py)")
    ap.add_argument("--replay-cams", default="", help="comma-separated subset of the recording's cameras (first = main)")
    ap.add_argument("--replay-speed", type=float, default=1.0)
    ap.add_argument("--replay-every", type=int, default=1, help="use every Nth image (Argoverse 2: 20 Hz -> 2 = 10 Hz)")
    ap.add_argument("--replay-start", type=float, default=0.0, help="seconds into the recording")
    ap.add_argument("--replay-loop", action="store_true")
    ap.add_argument("--tracker", type=int, default=1, help="draw tracked vehicles as models")
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--stride", type=int, default=None, help="use every Nth depth pixel for the map")
    ap.add_argument("--max-depth", type=float, default=None, help="metres; farther depth is not mapped")
    ap.add_argument("--radius", type=float, default=None, help="metres of map kept around the car")
    ap.add_argument("--carve-every", type=int, default=None)
    ap.add_argument("--conf-dist", type=float, default=8.0, help="depth closer than this counts fully in the fusion")
    ap.add_argument("--sync-tol", type=float, default=0.12, help="s: a camera's frame this much older is skipped")
    ap.add_argument("--init-frames", type=int, default=8, help="road-plane fits before mapping starts (1 camera)")
    ap.add_argument("--rear-axle", type=float, default=1.9, help="metres from the main camera back to the rear axle")
    ap.add_argument("--no-scale", action="store_true", help="trust the network's depth scale")
    ap.add_argument("--level", type=float, default=0.08, help="pitch / roll correction from the road plane per "
                    "frame (0 = off)")
    ap.add_argument("--anchor", type=float, default=0.5, help="share of the height difference between the road seen "
                    "now and the map's road taken out per frame (vertical drift; 0 = off)")
    ap.add_argument("--max-kbps", type=float, default=None, help="map streaming budget per viewer")
    ap.add_argument("--chunk-cache", type=int, default=600)
    ap.add_argument("--lookahead", type=float, default=15.0, help="m ahead of the car where map streaming starts")
    ap.add_argument("--preview-every", type=int, default=3, help="camera thumbnail every N frames (if asked)")
    ap.add_argument("--record", default="", help="save the drive as a scene bundle in this folder")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--https", type=int, default=0, help="serve HTTPS (needed for the phone camera page)")
    ap.add_argument("--cert", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--synth-bias", type=float, default=0.0, help="synthetic cameras: depth scale error (test)")
    ap.add_argument("--synth-noise", type=float, default=0.0)
    ap.add_argument("--synth-speed", type=float, default=8.0)
    a = ap.parse_args()

    if a.preset == "auto":
        a.preset = detect_preset()
    P = PRESETS[a.preset]
    for k, v in (("voxel", P["voxel"]), ("stride", P["stride"]), ("max_depth", P["max_depth"]),
                 ("radius", P["radius"]), ("seg_every", P["seg_every"]), ("carve_every", P["carve_every"]),
                 ("max_kbps", P["max_kbps"]), ("sem_cams", P["sem_cams"]), ("scene_cell", P["scene_cell"]),
                 ("scene_radius", P["scene_radius"]), ("scene_every", P["scene_every"])):
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.lod = P["lod"]
    a.sem_size = tuple(int(v) for v in a.sem_size.lower().split("x")) if a.sem_size else P["sem_size"]
    a.sem_size = (int(-(-a.sem_size[0] // 32) * 32), int(-(-a.sem_size[1] // 32) * 32))
    specs = camera_specs(a)
    synth = all(str(s["source"]).startswith("synth") for s in specs)
    gt_aux = bool(a.replay) and all(s["replay"][0].extra and s["replay"][0].extra.get("depth") for s in specs)
    gt_sem = bool(a.replay) and all(s["replay"][0].extra and s["replay"][0].extra.get("sem") for s in specs)
    if a.depth_size:
        a.depth_size = snap14(*(int(v) for v in a.depth_size.lower().split("x")))
    else:
        a.depth_size = (384, 216) if synth and a.depth in ("auto", "gt") else P["depth"]
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.depth == "auto":
        if synth or gt_aux:
            a.depth = "gt"
        else:
            w, h = a.depth_size
            cands = [os.path.join(ROOT, "weights", "live", f"da2s_metric_{w}x{h}_fp16.plan"),
                     os.path.join(ROOT, "weights", "live", f"da2s_metric_{w}x{h}.onnx")]
            a.depth = next((("trt:" if c.endswith(".plan") else "onnx:") + c for c in cands if os.path.exists(c)), "hf")
    if a.sem == "auto":
        w, h = a.sem_size
        eng = os.path.join(ROOT, "weights", "live", f"segformer_{w}x{h}_fp16.plan")
        onx = os.path.join(ROOT, "weights", "live", f"segformer_{w}x{h}.onnx")
        if synth or gt_sem:
            a.sem = "gt"
        elif os.path.exists(eng):
            a.sem = "trt:" + eng
        elif os.path.exists(onx):
            a.sem = "onnx:" + onx
        else:
            a.sem = "hf:" + P["sem"] if P["sem"] else "none"
    if a.seg == "auto":
        if synth:
            a.seg = "gt"
        elif P["seg"] is None:
            a.seg = "none"
        else:
            eng = os.path.join(ROOT, "weights", "live", P["seg"] + ".engine")
            a.seg = eng if os.path.exists(eng) else P["seg"] + ".pt"
    world = None
    if synth:
        from rv.live.synthetic import SyntheticRig, SyntheticWorld
        world = SyntheticWorld(speed=a.synth_speed)
        if len(specs) > 1:
            world.rig = SyntheticRig(world, specs[0].get("fps") or 10.0)
    groups = collections.Counter(s.get("sync") for s in specs if s.get("sync"))
    speed = a.replay_speed if a.replay else next((s.get("speed", 1.0) for s in specs if s.get("sync")), 1.0)
    clocks = {g: PlaybackClock(n, speed) for g, n in groups.items()}   # one recording, one clock
    cams = [LiveCamera(s, a.depth_size, world, clocks) for s in specs]
    log(f"preset {a.preset} on {device}: depth {a.depth} at {a.depth_size[0]}x{a.depth_size[1]}, segmentation "
        f"{a.seg}, classes {a.sem}, voxel {a.voxel} m, radius {a.radius} m; cameras: " +
        ", ".join(f"{c.name}={c.spec['source'] if not c.spec.get('replay') else 'replay'}" for c in cams) +
        (f"; in step: {dict(groups)}" if groups else ""))
    torch.set_grad_enabled(False)
    if device.type == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    pipe = Pipeline(a, cams, device)
    log(f"depth backend: {getattr(pipe.depth, 'label', 'ground truth (synthetic)')}")
    pipe.start()
    try:
        run_server(a, pipe)
    finally:
        pipe.shutdown()


if __name__ == "__main__":
    main()
