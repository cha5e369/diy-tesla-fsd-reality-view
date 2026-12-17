#!/usr/bin/env python3
"""Render the synthetic street (rv/live/synthetic.py) as a recording, to test recorded drives and video files as
live sources without real data:

  rig folder (rv/sources.load_rig): rig.json + one JPEG per camera and frame, the true ego poses, and with --depth /
             --sem the ground-truth depth (.npy, metres) and classes (.png) next to each image:
             python rt/live.py --replay rig:/tmp/rig
  videos     --video: one video per camera (Motion-JPEG .avi: every frame a keyframe; the frame's index stamped in a
             corner, so tests can tell frames apart);
             --split CAM: that camera's video in two clips (a drive recorded as one file per minute, like TeslaCam)

  python tools/synth_to_rig.py --out /tmp/rig --seconds 12 --cams front,left,right --depth --sem [--video]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rv.live.camera import mount_to_T  # noqa: E402
from rv.live.synthetic import SyntheticSource, SyntheticWorld  # noqa: E402

MOUNTS = {"front": dict(x=1.9, z=1.4, pitch=4), "left": dict(x=1.2, y=0.9, z=1.3, yaw=90, pitch=8),
          "right": dict(x=1.2, y=-0.9, z=1.3, yaw=-90, pitch=8), "rear": dict(x=-0.9, z=1.2, yaw=180, pitch=6)}
BITS, BLOCK = 12, 10


def stamp(img, k):
    """Writes k as BITS black / white blocks in the top-left corner (survives video compression)."""
    for b in range(BITS):
        v = 255 if (k >> b) & 1 else 0
        img[2:2 + BLOCK, 2 + b * BLOCK:2 + (b + 1) * BLOCK] = v
    return img


def read_stamp(img):
    """The index stamp() wrote (RGB or BGR image)."""
    g = img.mean(2) if img.ndim == 3 else img
    k = 0
    for b in range(BITS):
        if g[4:BLOCK, 4 + b * BLOCK:(b + 1) * BLOCK].mean() > 127:
            k |= 1 << b
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--cams", default="front,left,right")
    ap.add_argument("--size", default="384x216")
    ap.add_argument("--speed", type=float, default=7.0)
    ap.add_argument("--depth", action="store_true", help="write ground-truth depth next to the images")
    ap.add_argument("--sem", action="store_true", help="write ground-truth classes next to the images")
    ap.add_argument("--video", action="store_true", help="also write one video per camera (frame index stamped)")
    ap.add_argument("--split", default="", help="camera whose video is written as two clips")
    ap.add_argument("--no-images", action="store_true", help="videos only")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    world = SyntheticWorld(speed=a.speed)
    cams = a.cams.split(",")
    srcs = {c: SyntheticSource(c, world, mount_to_T(**MOUNTS[c]), hfov=90 if c == "front" else 100, size=(w, h))
            for c in cams}
    os.makedirs(a.out, exist_ok=True)
    rig = {"name": "synthetic", "description": "rv/live/synthetic.py rendered by tools/synth_to_rig.py",
           "origin": world.ego_pose(0.0)[:3, 3].tolist(), "cams": {}, "frames": {c: [] for c in cams}}
    writers = {}
    n = int(round(a.seconds * a.fps))
    for c in cams:
        os.makedirs(os.path.join(a.out, c), exist_ok=True)
        rig["cams"][c] = {"K": srcs[c].K.tolist(), "T_ego_cam": srcs[c].T_ego_cam.tolist(), "size": [w, h]}
    for k in range(n):
        t = k / a.fps
        for c in cams:
            rgb, z, lab, sem, T_we = srcs[c].render_at(t)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if not a.no_images:
                img = f"{c}/{k:06d}.jpg"
                cv2.imwrite(os.path.join(a.out, img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                extra = {}
                if a.depth:
                    extra["depth"] = f"{c}/{k:06d}_depth.npy"
                    np.save(os.path.join(a.out, extra["depth"]), z.astype(np.float32))
                if a.sem:
                    extra["sem"] = f"{c}/{k:06d}_sem.png"
                    cv2.imwrite(os.path.join(a.out, extra["sem"]), sem)
                rig["frames"][c].append([round(t, 4), img, T_we.tolist()] + ([extra] if extra else []))
            if a.video:
                part = 1 if (c == a.split and k >= n // 2) else 0
                key = (c, part)
                if key not in writers:
                    name = f"{c}.avi" if c != a.split else f"{c}_part{part + 1}.avi"
                    writers[key] = cv2.VideoWriter(os.path.join(a.out, name), cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (w, h))
                writers[key].write(stamp(bgr.copy(), k))
        if k % 20 == 0:
            print(f"frame {k}/{n}", flush=True)
    for wr in writers.values():
        wr.release()
    if not a.no_images:
        json.dump(rig, open(os.path.join(a.out, "rig.json"), "w"))
    print(f"{n} frames x {len(cams)} cameras -> {a.out}" + (f" (+ videos{', ' + a.split + ' split at ' + str(n // 2 / a.fps) + ' s' if a.split else ''})" if a.video else ""))


if __name__ == "__main__":
    main()
