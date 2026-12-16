#!/usr/bin/env python3
"""Calibrate a camera (intrinsics + lens distortion) with a printed checkerboard, for the live mode (rt/live.py).
A calibrated camera gives straight walls and a correctly scaled map; an uncalibrated one only gets a field-of-view
guess (--hfov in rt/live.py).

  python tools/calibrate_camera.py --source 0 --board 9x6 --square 0.025 --out configs/live/calib_front.json
  python tools/calibrate_camera.py --source dashcam_clip.mp4 --fisheye --out configs/live/calib_dash.json
  python tools/calibrate_camera.py --source csi:0 --gst 1 ...                    (Jetson CSI camera)

--board is the count of INNER corners (a 10x7-square board has 9x6). Move the board through the whole picture,
tilted, near and far; a frame is kept when the board was found and differs enough from the ones already kept.
Wide dashcams (> ~120 deg) need --fisheye. Headless: it prints progress (no window unless --show 1).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rv.live.camera import OpenCVSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="device index, /dev/videoN, csi:N, rtsp://..., or a video file")
    ap.add_argument("--board", default="9x6", help="inner corners per row x per column")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres (scale of the board)")
    ap.add_argument("--fisheye", action="store_true", help="fisheye model (k1..k4), for very wide lenses")
    ap.add_argument("--frames", type=int, default=25, help="views to collect")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--gst", type=int, default=0, help="Jetson GStreamer hardware decode (rv/live/camera.py)")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=300.0, help="give up after this many seconds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols, rows = (int(v) for v in a.board.lower().split("x"))
    obj = np.zeros((rows * cols, 1, 3), np.float32)
    obj[:, 0, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square

    src = OpenCVSource("calib", a.source, a.width, a.height, 30, fourcc="MJPG", gst=bool(a.gst), loop=False).start()
    seen, corners, size, last_seq, t_end = [], [], None, 0, time.monotonic() + a.timeout
    print(f"looking for a {cols}x{rows} board ({a.frames} views needed) ...", flush=True)
    while len(corners) < a.frames and time.monotonic() < t_end:
        fr = src.slot.wait_newer(last_seq, timeout=1.0)
        if fr is None:
            if src.error:
                print(f"camera: {src.error}", flush=True)
            if src.is_file and src._thread is not None and not src._thread.is_alive():
                break
            continue
        last_seq = fr.seq
        gray = cv2.cvtColor(fr.rgb(), cv2.COLOR_RGB2GRAY)
        size = gray.shape[::-1]
        s = 640 / max(size)                                     # fast search on a small copy, refine at full size
        small = cv2.resize(gray, None, fx=s, fy=s) if s < 1 else gray
        ok, c = cv2.findChessboardCorners(small, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH +
                                          cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            if a.show:
                cv2.imshow("calibrate", gray)
                cv2.waitKey(1)
            continue
        c = c / (s if s < 1 else 1)
        c = cv2.cornerSubPix(gray, c.astype(np.float32), (7, 7), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
        # a new view must move the board: centre, size or tilt differs from every kept view
        cen, span = c[:, 0].mean(0) / size, np.ptp(c[:, 0], 0) / size
        desc = np.r_[cen, span, (c[0, 0] - c[-1, 0]) / np.linalg.norm(c[0, 0] - c[-1, 0])]
        if any(np.linalg.norm(desc - d) < 0.08 for d in seen):
            continue
        seen.append(desc)
        corners.append(c)
        print(f"  view {len(corners)}/{a.frames}", flush=True)
        if a.show:
            vis = cv2.drawChessboardCorners(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (cols, rows), c, True)
            cv2.imshow("calibrate", vis)
            cv2.waitKey(1)
    src.stop()
    if len(corners) < 8:
        sys.exit(f"only {len(corners)} usable views: show the board in more positions and tilts")
    objs = [obj] * len(corners)
    if a.fisheye:
        K, D = np.zeros((3, 3)), np.zeros((4, 1))
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_CHECK_COND
        try:
            rms, K, D, _, _ = cv2.fisheye.calibrate(objs, corners, size, K, D, flags=flags,
                                                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7))
        except cv2.error:                                       # an ill-conditioned view: retry without the check
            rms, K, D, _, _ = cv2.fisheye.calibrate(objs, corners, size, K, D,
                                                    flags=flags & ~cv2.fisheye.CALIB_CHECK_COND)
        dist = D.ravel().tolist()
    else:
        rms, K, D, _, _ = cv2.calibrateCamera([o[:, 0] for o in objs], corners, size, None, None)
        dist = D.ravel().tolist()
    hfov = float(np.degrees(2 * np.arctan(size[0] / 2 / K[0, 0])))
    out = {"model": "fisheye" if a.fisheye else "pinhole", "size": list(size), "K": K.tolist(), "dist": dist,
           "rms_px": float(rms), "hfov_deg": round(hfov, 1), "views": len(corners), "board": a.board,
           "square_m": a.square}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"RMS reprojection error {rms:.3f} px (good: < 0.5), horizontal FOV {hfov:.1f} deg -> {a.out}")
    if rms > 1.0:
        print("  high error: more views, a flatter board, or --fisheye for a wide lens")


if __name__ == "__main__":
    main()
