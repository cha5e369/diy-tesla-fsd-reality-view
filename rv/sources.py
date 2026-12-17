"""Frame sources: a nuScenes scene (6 calibrated cameras + ego poses) or a plain video file."""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .geom import inv_T, make_T, quat_to_rot

NUSC_CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


@dataclass
class CamFrame:
    t: float                 # seconds
    path: str
    K: np.ndarray            # 3x3 at the file's resolution
    T_ego_cam: np.ndarray    # 4x4
    T_world_ego: np.ndarray  # 4x4 ego pose at this camera's exposure
    extra: dict = None       # optional ground truth next to the image (rig folders): {"depth": path, "sem": path}


@dataclass
class Scene:
    name: str
    description: str
    cams: list
    frames: dict                       # cam -> [CamFrame] in time order
    master: list = field(default_factory=list)  # [(t, {cam: index})] driven by the first camera
    size: tuple = (1600, 900)          # file resolution (w, h)

    def ego_track(self):
        """World pose of the ego car at each master frame (from the master camera's pose)."""
        c0 = self.cams[0]
        return [self.frames[c0][m[c0]].T_world_ego for _, m in self.master]


def _load_table(root, version, name):
    with open(os.path.join(root, version, name + ".json")) as f:
        return json.load(f)


def find_nuscenes_version(root):
    for v in ("v1.0-mini", "v1.0-trainval", "v1.0-test"):
        if os.path.isdir(os.path.join(root, v)):
            return v
    raise FileNotFoundError(f"no v1.0-* metadata folder under {root}")


def nuscenes_scenes(root):
    version = find_nuscenes_version(root)
    return [(s["name"], s["description"]) for s in _load_table(root, version, "scene")]


def load_nuscenes(root, scene_name, cams=NUSC_CAMS, max_frames=None):
    version = find_nuscenes_version(root)
    scene = next((s for s in _load_table(root, version, "scene") if s["name"] == scene_name), None)
    if scene is None:
        raise KeyError(f"{scene_name} not in {root}/{version}/scene.json")
    samples = {s["token"]: s for s in _load_table(root, version, "sample")}
    sensors = {s["token"]: s for s in _load_table(root, version, "sensor")}
    calib = {c["token"]: c for c in _load_table(root, version, "calibrated_sensor")}
    poses = {p["token"]: p for p in _load_table(root, version, "ego_pose")}
    sdata = _load_table(root, version, "sample_data")
    sd_by_token = {d["token"]: d for d in sdata}

    def channel(d):
        return sensors[calib[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]

    first = scene["first_sample_token"]
    origin = None
    frames = {}
    for cam in cams:
        start = next((d for d in sdata if d["sample_token"] == first and channel(d) == cam), None)
        if start is None:
            raise KeyError(f"{cam} missing in {scene_name}")
        # Walk back to the very first sweep of this scene, then forward through every sweep.
        d = start
        while d["prev"] and samples.get(sd_by_token[d["prev"]]["sample_token"], {}).get("scene_token") == scene["token"]:
            d = sd_by_token[d["prev"]]
        out = []
        while d is not None:
            if samples[d["sample_token"]]["scene_token"] != scene["token"]:
                break
            path = os.path.join(root, d["filename"])
            if os.path.exists(path):
                c = calib[d["calibrated_sensor_token"]]
                p = poses[d["ego_pose_token"]]
                if origin is None:
                    origin = np.array(p["translation"], dtype=np.float64)
                T_we = make_T(quat_to_rot(p["rotation"]), np.array(p["translation"]) - origin)
                T_ec = make_T(quat_to_rot(c["rotation"]), np.array(c["translation"]))
                out.append(CamFrame(d["timestamp"] * 1e-6, path, np.array(c["camera_intrinsic"]), T_ec, T_we))
            d = sd_by_token[d["next"]] if d["next"] else None
        if not out:
            raise FileNotFoundError(f"no image files for {cam} in {scene_name} under {root}")
        frames[cam] = out
        size = (start["width"], start["height"])

    t0 = min(f[0].t for f in frames.values())
    for f in frames.values():
        for cf in f:
            cf.t -= t0
    master = []
    ts = {c: np.array([cf.t for cf in frames[c]]) for c in cams}
    for i, cf in enumerate(frames[cams[0]]):
        m = {cams[0]: i}
        ok = True
        for c in cams[1:]:
            j = int(np.argmin(np.abs(ts[c] - cf.t)))
            if abs(ts[c][j] - cf.t) > 0.06:
                ok = False
            m[c] = j
        if ok:
            master.append((cf.t, m))
    if max_frames:
        master = master[:max_frames]
    return Scene(scene_name, scene["description"], list(cams), frames, master, size)


class VideoReader:
    """Decode an mp4 into RGB uint8 frames (optionally a time window and a crop)."""

    def __init__(self, path, start=0.0, duration=None, resize_w=None, crop=None, every=1):
        self.path, self.start, self.duration = path, start, duration
        self.resize_w, self.crop, self.every = resize_w, crop, every
        import av
        with av.open(path) as c:
            s = c.streams.video[0]
            self.fps = float(s.average_rate or 30)
            self.src_size = (s.codec_context.width, s.codec_context.height)

    def __iter__(self):
        import av
        import cv2
        with av.open(self.path) as c:
            s = c.streams.video[0]
            if self.start > 0:
                c.seek(int(self.start / s.time_base), stream=s, any_frame=False, backward=True)
            n = 0
            for fr in c.decode(s):
                t = float(fr.pts * s.time_base) if fr.pts is not None else n / self.fps
                if t < self.start - 1e-3:
                    continue
                if self.duration is not None and t > self.start + self.duration:
                    break
                n += 1
                if (n - 1) % self.every:
                    continue
                img = fr.to_ndarray(format="rgb24")
                if self.crop:
                    x, y, w, h = self.crop
                    img = img[y:y + h, x:x + w]
                if self.resize_w and img.shape[1] != self.resize_w:
                    h = int(round(img.shape[0] * self.resize_w / img.shape[1] / 16) * 16)
                    img = cv2.resize(img, (self.resize_w, h), interpolation=cv2.INTER_AREA)
                yield t - self.start, img


__all__ = ["NUSC_CAMS", "CamFrame", "Scene", "load_nuscenes", "nuscenes_scenes", "VideoReader", "inv_T"]


AV2_CAMS = ["ring_front_center", "ring_front_right", "ring_side_right", "ring_rear_right", "ring_rear_left",
            "ring_side_left", "ring_front_left"]


def load_av2(log_dir, cams=AV2_CAMS, max_frames=None, every=1):
    """Argoverse 2 sensor log: 7 ring cameras at 20 Hz, intrinsics, extrinsics (OpenCV camera frame -> ego) and
    city_SE3_egovehicle poses (ego at lidar sweep times, interpolated to each image's timestamp)."""
    import pandas as pd
    intr = pd.read_feather(os.path.join(log_dir, "calibration", "intrinsics.feather")).set_index("sensor_name")
    extr = pd.read_feather(os.path.join(log_dir, "calibration", "egovehicle_SE3_sensor.feather")).set_index("sensor_name")
    poses = pd.read_feather(os.path.join(log_dir, "city_SE3_egovehicle.feather")).sort_values("timestamp_ns")
    pt = poses["timestamp_ns"].to_numpy()
    origin = poses[["tx_m", "ty_m", "tz_m"]].to_numpy()[0]

    def pose_at(ts):
        j = int(np.clip(np.searchsorted(pt, ts), 1, len(pt) - 1))
        r = poses.iloc[j - 1] if abs(pt[j - 1] - ts) < abs(pt[j] - ts) else poses.iloc[j]
        a, b = poses.iloc[j - 1], poses.iloc[j]
        s = float(np.clip((ts - pt[j - 1]) / max(pt[j] - pt[j - 1], 1), 0, 1))
        t = (1 - s) * a[["tx_m", "ty_m", "tz_m"]].to_numpy(float) + s * b[["tx_m", "ty_m", "tz_m"]].to_numpy(float)
        return make_T(quat_to_rot(r[["qw", "qx", "qy", "qz"]].to_numpy(float)), t - origin)

    frames = {}
    size = None
    for cam in cams:
        d = os.path.join(log_dir, "sensors", "cameras", cam)
        files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))[::every]
        ci, ce = intr.loc[cam], extr.loc[cam]
        K = np.array([[ci.fx_px, 0, ci.cx_px], [0, ci.fy_px, ci.cy_px], [0, 0, 1.0]])
        T_ec = make_T(quat_to_rot([ce.qw, ce.qx, ce.qy, ce.qz]), np.array([ce.tx_m, ce.ty_m, ce.tz_m]))
        frames[cam] = [CamFrame(int(f[:-4]) * 1e-9, os.path.join(d, f), K, T_ec, pose_at(int(f[:-4]))) for f in files]
        if size is None:
            size = (int(ci.width_px), int(ci.height_px))
    t0 = min(f[0].t for f in frames.values())
    for f in frames.values():
        for cf in f:
            cf.t -= t0
    ts = {c: np.array([cf.t for cf in frames[c]]) for c in cams}
    master = []
    for i, cf in enumerate(frames[cams[0]]):
        m = {cams[0]: i}
        ok = True
        for c in cams[1:]:
            j = int(np.argmin(np.abs(ts[c] - cf.t)))
            ok &= abs(ts[c][j] - cf.t) < 0.03 * every
            m[c] = j
        if ok:
            master.append((cf.t, m))
    if max_frames:
        master = master[:max_frames]
    name = os.path.basename(os.path.normpath(log_dir))[:8]
    return Scene(f"av2-{name}", "Argoverse 2 sensor log", list(cams), frames, master, size)


def load_rig(rig_dir, cams=None, max_frames=None, every=1, tol=0.02):
    """Generic rig folder written by tools/*_to_rig.py: rig.json + pinhole images. rig.json: {"name", "cams": {cam:
    {"K", "T_ego_cam", "size"}}, "frames": {cam: [[t, image, T_world_ego(, {"depth": .npy | 16-bit .png mm,
    "sem": .png classes})], ...]}}; the optional fourth entry is ground truth the live replay can use."""
    with open(os.path.join(rig_dir, "rig.json")) as f:
        rig = json.load(f)
    cams = cams or list(rig["cams"])
    frames = {}
    for c in cams:
        K = np.array(rig["cams"][c]["K"])
        T_ec = np.array(rig["cams"][c]["T_ego_cam"])
        frames[c] = [CamFrame(f[0], os.path.join(rig_dir, f[1]), K, T_ec, np.array(f[2]),
                              {k: os.path.join(rig_dir, v) for k, v in f[3].items()} if len(f) > 3 and f[3] else None)
                     for f in rig["frames"][c][::every]]
    t0 = min(f[0].t for f in frames.values())
    origin = frames[cams[0]][0].T_world_ego[:3, 3].copy()
    for f in frames.values():
        for cf in f:
            cf.t -= t0
            cf.T_world_ego = cf.T_world_ego.copy()
            cf.T_world_ego[:3, 3] -= origin
    ts = {c: np.array([cf.t for cf in frames[c]]) for c in cams}
    master = []
    for i, cf in enumerate(frames[cams[0]]):
        m = {cams[0]: i}
        ok = True
        for c in cams[1:]:
            j = int(np.argmin(np.abs(ts[c] - cf.t)))
            ok &= abs(ts[c][j] - cf.t) < tol * every
            m[c] = j
        if ok:
            master.append((cf.t, m))
    if max_frames:
        master = master[:max_frames]
    return Scene(rig["name"], rig.get("description", ""), list(cams), frames, master, tuple(rig["cams"][cams[0]]["size"]))
