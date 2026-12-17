"""Live camera input.

Sources (all keep ONLY their newest frame, so a slow pipeline drops frames instead of falling behind: latency stays
bounded by one processing step, never by a growing buffer):

  OpenCVSource    USB webcams and dashcams (V4L2), RTSP / HTTP streams (IP cameras, Wi-Fi dashcams, OBS), video
                  files or playlists of them played back in real time, and GStreamer pipelines ("gst:..."; on a
                  Jetson the hardware decoders and CSI cameras, see gst_pipeline()).
  IngestSource    JPEG frames pushed over a WebSocket, e.g. a phone camera (rt/cam.html). They are decoded only
                  when the pipeline actually uses one.
  ReplaySource    the images of a recorded multi-camera drive (rv/sources.py: Argoverse 2, nuScenes, rig folders)
                  at their timestamps, with the true ego pose (and ground-truth depth / classes when a rig has them).
  SyntheticSource rv/live/synthetic.py: a street with ground-truth depth, labels, classes and poses.

Sources that replay one recording (the video files of several cameras of the same drive, a dataset's cameras) share
a PlaybackClock: they start together and pace their frames by media time, so the cameras stay in step.

CameraModel holds the intrinsics (and lens distortion, pinhole or fisheye, from tools/calibrate_camera.py) and
builds the maps that turn a raw frame into the small, undistorted, centred pinhole image the depth network sees.
"""
import json
import math
import os
import sys
import threading
import time
import numpy as np

# low-latency RTSP through OpenCV's FFmpeg backend: TCP, no buffering (read when the first capture opens)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0")


class Frame:
    """One captured image. `t` is time.monotonic() at capture (pushed frames: at arrival)."""

    __slots__ = ("t", "seq", "_bgr", "_rgb", "jpeg", "depth", "labels", "sem", "gt_pose", "meta")

    def __init__(self, t, seq, bgr=None, rgb=None, jpeg=None, depth=None, labels=None, sem=None, gt_pose=None,
                 meta=None):
        self.t, self.seq = t, seq
        self._bgr, self._rgb, self.jpeg = bgr, rgb, jpeg
        self.depth, self.labels, self.sem, self.gt_pose, self.meta = depth, labels, sem, gt_pose, meta

    def rgb(self):
        """RGB uint8 (H, W, 3); decoded / converted once, on first use (most pushed frames are never used)."""
        if self._rgb is None:
            import cv2
            if self._bgr is None and self.jpeg is not None:       # JPEG (or PNG: replayed rig images)
                self._bgr = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if self._bgr is None:
                    raise ValueError("undecodable image frame")
            self._rgb = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2RGB)
        return self._rgb


class LatestSlot:
    """Holds the newest frame of a source; readers wait for one newer than what they already have."""

    def __init__(self):
        self.cv = threading.Condition()
        self.frame = None
        self.seq = 0

    def put(self, **kw):
        with self.cv:
            self.seq += 1
            self.frame = Frame(seq=self.seq, **kw)
            self.cv.notify_all()
            return self.frame

    def latest(self):
        return self.frame

    def wait_newer(self, seq, timeout=None):
        """The newest frame with a sequence number above `seq`, or None after `timeout` seconds."""
        end = None if timeout is None else time.monotonic() + timeout
        with self.cv:
            while self.frame is None or self.frame.seq <= seq:
                rest = None if end is None else end - time.monotonic()
                if rest is not None and rest <= 0:
                    return None
                self.cv.wait(rest)
            return self.frame


class Source:
    """Base class: a named camera feeding a LatestSlot."""
    kind = "base"

    def __init__(self, name):
        self.name = name
        self.slot = LatestSlot()
        self.error = None
        self.n_in = 0
        self._rate = _Rate()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is None and hasattr(self, "_run"):
            self._thread = threading.Thread(target=self._run_safe, name=f"cam-{self.name}", daemon=True)
            self._thread.start()
        return self

    def _run_safe(self):
        try:
            self._run()
        except Exception as e:  # noqa: BLE001 - reported in the stats, the server keeps running
            self.error = f"{type(e).__name__}: {e}"
            print(f"camera {self.name}: {self.error}", file=sys.stderr, flush=True)

    def stop(self):
        self._stop.set()

    def _put(self, **kw):
        self.n_in += 1
        self._rate.tick()
        return self.slot.put(**kw)

    def stats(self):
        f = self.slot.latest()
        return {"name": self.name, "kind": self.kind, "fps_in": round(self._rate.fps(), 1), "frames": self.n_in,
                "age_ms": round((time.monotonic() - f.t) * 1e3) if f else None, "error": self.error}


class _Rate:
    """Events per second over the last ~2 s."""

    def __init__(self, window=2.0):
        self.window, self.ts = window, []

    def tick(self, t=None):
        t = time.monotonic() if t is None else t
        self.ts.append(t)
        while self.ts and self.ts[0] < t - self.window:
            self.ts.pop(0)

    def fps(self):
        if len(self.ts) < 2:
            return 0.0
        return (len(self.ts) - 1) / max(self.ts[-1] - self.ts[0], 1e-6)


def is_jetson():
    return os.path.exists("/etc/nv_tegra_release") or "tegra" in os.uname().release.lower()


def gst_pipeline(spec, width=1280, height=720, fps=30, codec="h264"):
    """GStreamer pipeline (for cv2.CAP_GSTREAMER) that decodes on a Jetson's hardware and hands OpenCV a BGR frame,
    always the newest one (appsink drop=true max-buffers=1).
      csi:N            CSI camera N (Raspberry Pi v2 / IMX219, IMX477, ...) through nvarguscamerasrc
      /dev/videoN, N   USB camera sending MJPEG, decoded by nvv4l2decoder
      rtsp://...       H.264 / H.265 stream (codec="h265" for the latter)"""
    sink = "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
    spec = str(spec)
    if spec.startswith("csi:"):
        return (f"nvarguscamerasrc sensor-id={int(spec[4:])} ! video/x-raw(memory:NVMM),width={width},height={height},"
                f"framerate={fps}/1 ! nvvidconv ! video/x-raw,format=BGRx ! {sink}")
    if spec.startswith("rtsp://") or spec.startswith("rtsps://"):
        c = "h265" if codec.lower() in ("h265", "hevc") else "h264"
        return (f"rtspsrc location={spec} latency=0 drop-on-latency=true ! rtp{c}depay ! {c}parse ! nvv4l2decoder ! "
                f"nvvidconv ! video/x-raw,format=BGRx ! {sink}")
    dev = f"/dev/video{int(spec)}" if spec.isdigit() else spec
    return (f"v4l2src device={dev} io-mode=2 ! image/jpeg,width={width},height={height},framerate={fps}/1 ! "
            f"nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx ! {sink}")


class PlaybackClock:
    """Shared clock of the sources that replay one recording. Each member calls start() when its file is open (or
    when it begins its next pass); when all have, they get the same start time and pace their frames from it by
    media time. A member that never arrives (a missing file) holds the others up for at most `wait` seconds."""

    def __init__(self, n, speed=1.0, wait=10.0):
        self.n, self.speed, self.wait = int(n), float(speed), float(wait)
        self.cv = threading.Condition()
        self.epoch, self.arrived, self.t0 = 0, 0, None

    def start(self):
        with self.cv:
            ep = self.epoch
            self.arrived += 1
            if self.arrived >= self.n:
                self._go()
                return self.t0
            end = time.monotonic() + self.wait
            while self.epoch == ep:
                rest = end - time.monotonic()
                if rest <= 0:                              # someone is missing: go without it
                    self._go()
                    break
                self.cv.wait(rest)
            return self.t0

    def _go(self):
        self.t0 = time.monotonic() + 0.05
        self.epoch += 1
        self.arrived = 0
        self.cv.notify_all()


def playlist_of(spec):
    """A source spec that names video files -> [(path, start offset s or None)], else None. A spec is a path, or a
    list of paths / {"path": ..., "t": seconds from the start of the recording} (a drive split in clips)."""
    items = spec if isinstance(spec, (list, tuple)) else [spec]
    out = []
    for it in items:
        path, off = (it.get("path"), it.get("t")) if isinstance(it, dict) else (it, None)
        s = str(path)
        if s.isdigit() or "://" in s or s.startswith(("gst:", "csi:", "/dev/")) or not os.path.isfile(s):
            return None
        out.append((s, None if off is None else float(off)))
    return out or None


class OpenCVSource(Source):
    """A camera, stream or file through cv2.VideoCapture, read on its own thread (which also drains the driver's
    buffer, the usual cause of seconds of lag with USB and RTSP cameras). Reconnects when a stream drops.
    Files (or a playlist of clips) play at their own frame rate (speed x), looping if loop=True: a recorded drive
    replayed as if live; with a PlaybackClock, in step with the other cameras of the same recording. A replayed
    frame's time is its media time on the shared clock, so frames of the same instant carry the same time."""
    kind = "opencv"

    def __init__(self, name, spec, width=None, height=None, fps=None, fourcc=None, gst=False, codec="h264",
                 loop=True, speed=1.0, clock=None):
        super().__init__(name)
        self.spec, self.width, self.height, self.fps = spec, width, height, fps
        self.fourcc, self.gst, self.codec, self.loop, self.speed = fourcc, gst, codec, loop, speed
        self.clock = clock
        self.playlist = playlist_of(spec)
        self.is_file = self.playlist is not None
        if self.clock is not None:
            self.speed = self.clock.speed
        if str(spec).startswith("csi:"):
            self.gst = True
        self.media_t = 0.0

    def _open(self, spec=None):
        import cv2
        s = str(self.spec if spec is None else spec)
        if s.startswith("gst:"):
            return cv2.VideoCapture(s[4:], cv2.CAP_GSTREAMER)
        if self.gst and not self.is_file:
            p = gst_pipeline(s, self.width or 1280, self.height or 720, int(self.fps or 30), self.codec)
            return cv2.VideoCapture(p, cv2.CAP_GSTREAMER)
        if s.isdigit() or s.startswith("/dev/video"):
            idx = int(s) if s.isdigit() else s
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(idx)
            if self.fourcc:                        # MJPG: 30 fps at 720p over USB 2 (raw YUYV is often 5-10 fps)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            if self.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.fps:
                cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap = cv2.VideoCapture(s)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        if self.is_file:
            self._run_files()
            return
        backoff = 0.5
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.error = f"cannot open {self.spec}"
                time.sleep(backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            self.error, backoff = None, 0.5
            fails = 0
            while not self._stop.is_set():
                ok, bgr = cap.read()
                t = time.monotonic()
                if not ok or bgr is None:
                    fails += 1
                    if fails > 30:                  # the stream dropped: reopen it
                        self.error = "stream lost, reconnecting"
                        break
                    time.sleep(0.01)
                    continue
                fails = 0
                self._put(t=t, bgr=bgr)
            cap.release()

    def _run_files(self):
        while not self._stop.is_set():
            t0 = self.clock.start() if self.clock is not None else time.monotonic()
            end = 0.0
            for path, off in self.playlist:
                if self._stop.is_set():
                    return
                cap = self._open(path)
                if not cap.isOpened():
                    self.error = f"cannot open {path}"
                    continue
                self.error = None
                end = self._play_file(cap, end if off is None else off, t0)
                cap.release()
            if not self.loop:
                break

    def _play_file(self, cap, offset, t0):
        """Plays one clip that starts `offset` s into the recording; returns the media time of its end."""
        import cv2
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n, media = 0, offset
        while not self._stop.is_set():
            ok, bgr = cap.read()
            if not ok:
                return media + 1.0 / fps
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1e3
            media = offset + (pos if pos > 0 else n / fps)
            n += 1
            due = t0 + media / self.speed
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:                      # far behind (slow decoder): skip ahead instead of lagging
                continue
            self.media_t = media
            self._put(t=due if self.clock is not None else time.monotonic(), bgr=bgr)
        return media


class IngestSource(Source):
    """Frames pushed from outside (the phone page rt/cam.html over a WebSocket). No thread: push() stores the JPEG
    bytes, and the pipeline decodes only the frames it takes."""
    kind = "ingest"

    def __init__(self, name):
        super().__init__(name)
        self.bytes_in = 0
        self.clients = 0

    def push(self, jpeg, t=None, meta=None):
        self.bytes_in += len(jpeg)
        return self._put(t=time.monotonic() if t is None else t, jpeg=bytes(jpeg), meta=meta)


class ReplaySource(Source):
    """The images of one camera of a recorded drive (rv/sources.py CamFrames: Argoverse 2, nuScenes, rig folders)
    played at their timestamps (speed x) on the recording's PlaybackClock. Frames carry the true ego pose at their
    exposure (gt_pose: the odometry's error is measured against it), and ground-truth depth / semantic classes when
    the rig folder has them (CamFrame.extra {"depth": .npy metres or 16-bit .png millimetres, "sem": .png})."""
    kind = "replay"

    def __init__(self, name, frames, clock=None, speed=1.0, loop=False, start=0.0):
        super().__init__(name)
        self.frames, self.clock, self.loop, self.start_s = frames, clock, loop, float(start)
        self.speed = clock.speed if clock is not None else float(speed)

    @staticmethod
    def _aux(path, kind):
        import cv2
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32 if kind == "depth" else np.uint8)
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"cannot read {path}")
        return a.astype(np.float32) / 1000.0 if kind == "depth" else a.astype(np.uint8)

    def _run(self):
        while not self._stop.is_set():
            t0 = self.clock.start() if self.clock is not None else time.monotonic()
            for cf in self.frames:
                if cf.t < self.start_s:
                    continue
                due = t0 + (cf.t - self.start_s) / self.speed
                while not self._stop.is_set() and due - time.monotonic() > 0:
                    time.sleep(min(0.05, due - time.monotonic()))
                if self._stop.is_set():
                    return
                if time.monotonic() - due > 0.5:          # far behind: skip ahead instead of lagging
                    continue
                with open(cf.path, "rb") as f:
                    data = f.read()
                extra = getattr(cf, "extra", None) or {}
                depth = self._aux(extra["depth"], "depth") if extra.get("depth") else None
                sem = self._aux(extra["sem"], "sem") if extra.get("sem") else None
                self._put(t=due, jpeg=data, depth=depth, sem=sem, gt_pose=cf.T_world_ego)
            if not self.loop:
                break


# ------------------------------------------------------------------------------------------------- camera model
class CameraModel:
    """Intrinsics at a reference image size, optional lens distortion (OpenCV pinhole k1,k2,p1,p2,k3[,...] or
    fisheye k1..k4) and how the camera sits on the car (T_ego_cam, or None: found from the road plane)."""

    def __init__(self, K, size, dist=None, fisheye=False, name="cam", T_ego_cam=None):
        self.K = np.asarray(K, np.float64).reshape(3, 3)
        self.size = (int(size[0]), int(size[1]))
        self.dist = None if dist is None or not np.any(np.asarray(dist)) else np.asarray(dist, np.float64).ravel()
        self.fisheye = bool(fisheye)
        self.name = name
        self.T_ego_cam = None if T_ego_cam is None else np.asarray(T_ego_cam, np.float64)

    @staticmethod
    def from_hfov(width, height, hfov_deg, name="cam"):
        f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
        return CameraModel([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], (width, height), name=name)

    @staticmethod
    def load(path):
        """tools/calibrate_camera.py output: {"model": "pinhole"|"fisheye", "size": [w, h], "K": 3x3, "dist": [...]}"""
        with open(path) as f:
            d = json.load(f)
        return CameraModel(d["K"], d["size"], d.get("dist"), d.get("model") == "fisheye", name=d.get("name", "cam"))

    @property
    def hfov(self):
        return math.degrees(2 * math.atan(self.size[0] / 2 / self.K[0, 0]))

    def scaled(self, width, height):
        sx, sy = width / self.size[0], height / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return CameraModel(K, (width, height), self.dist, self.fisheye, self.name, self.T_ego_cam)


class Rectifier:
    """Raw frame (any size) -> undistorted pinhole image at out_size with the principal point in the centre, on the
    CPU with OpenCV (a few ms on a Jetson at depth-network size, no GPU upload of the full frame). A large frame is
    first shrunk with area averaging (no aliasing), then remapped. Without distortion and with a centred principal
    point this is a plain resize. out_hfov narrows a very wide lens (a 140 deg fisheye dashcam): the depth network
    and the map gain resolution where it matters, the far edges are dropped."""

    def __init__(self, model, out_size, out_hfov=None):
        self.model, self.out_size, self.out_hfov = model, (int(out_size[0]), int(out_size[1])), out_hfov
        self._key, self._maps = None, None
        ow, oh = self.out_size
        hf = min(out_hfov or model.hfov, model.hfov if not model.fisheye else 179.0)
        f = ow / 2 / math.tan(math.radians(hf) / 2)
        # pinhole: keep the calibrated focal (only rescaled) unless a narrower field of view was asked for
        if model.dist is None and not model.fisheye and out_hfov is None:
            f = model.K[0, 0] * ow / model.size[0]
        self.K = np.array([[f, 0, ow / 2], [0, f * (model.K[1, 1] / model.K[0, 0]), oh / 2], [0, 0, 1.0]])

    def _prepare(self, w, h):
        import cv2
        ow, oh = self.out_size
        pre = max(1.0, min(w / (ow * 1.5), h / (oh * 1.5)))        # shrink to ~1.5x the output first
        pw, ph = int(round(w / pre)), int(round(h / pre))
        m = self.model.scaled(pw, ph)
        plain = (m.dist is None and not m.fisheye and abs(m.K[0, 2] - pw / 2) < 1 and abs(m.K[1, 2] - ph / 2) < 1
                 and abs(m.K[0, 0] * ow / pw - self.K[0, 0]) < 0.5 and abs(m.K[1, 1] * oh / ph - self.K[1, 1]) < 0.5)
        if plain:
            maps = None
        elif m.fisheye:
            D = np.zeros(4) if m.dist is None else np.resize(m.dist, 4)
            mx, my = cv2.fisheye.initUndistortRectifyMap(m.K, D, np.eye(3), self.K, (ow, oh), cv2.CV_16SC2)
            maps = (mx, my)
        else:
            mx, my = cv2.initUndistortRectifyMap(m.K, m.dist, None, self.K, (ow, oh), cv2.CV_16SC2)
            maps = (mx, my)
        self._key, self._maps, self._pre = (w, h), maps, (pw, ph)

    def __call__(self, rgb, nearest=False):
        """nearest: for depth maps and class maps (no blending of values across a border)."""
        import cv2
        h, w = rgb.shape[:2]
        if self._key != (w, h):
            self._prepare(w, h)
        pw, ph = self._pre
        down = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
        img = rgb if (pw, ph) == (w, h) else cv2.resize(rgb, (pw, ph), interpolation=down)
        if self._maps is None:
            ow, oh = self.out_size
            return img if (pw, ph) == (ow, oh) else cv2.resize(img, (ow, oh), interpolation=down)
        return cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)


def mount_to_T(x=0.0, y=0.0, z=1.4, yaw=0.0, pitch=0.0, roll=0.0):
    """Camera pose on the car -> T_ego_cam. Ego frame: x forward, y left, z up, origin on the road below the rear
    axle. yaw: degrees to the left (90 = left side camera, 180 = rear); pitch: degrees down; roll: degrees clockwise
    as seen from behind the camera."""
    def R(axis, a):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        if axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    base = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])     # OpenCV camera looking along ego +x
    T = np.eye(4)
    T[:3, :3] = R("z", yaw) @ R("y", pitch) @ R("x", roll) @ base
    T[:3, 3] = (x, y, z)
    return T
