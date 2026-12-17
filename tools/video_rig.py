#!/usr/bin/env python3
"""A live-mode config (rt/live.py --config) for the video files of one drive, played back in step: every camera on
one PlaybackClock, a drive split in clips played as one playlist per camera.

  # TeslaCam: a SavedClips / SentryClips event folder, or RecentClips (files YYYY-MM-DD_HH-MM-SS-<camera>.mp4)
  python tools/video_rig.py teslacam /media/TESLADRIVE/TeslaCam/SavedClips/2026-12-01_18-30-12 --out teslacam.json
  # any files, NAME=PATH (the first one drives the odometry); --layout gives the cameras a mount
  python tools/video_rig.py files front=front.mp4 left=left.mp4 right=right.mp4 --layout ring3 --out drive.json
  python rt/live.py --config teslacam.json

Mounts and fields of view written here are STARTING VALUES, not measurements: the depth network, the odometry and
the fusion of several cameras need each camera's field of view (better: a calibration, tools/calibrate_camera.py)
and where it sits on the car (x forward, y left, z up from the road below the rear axle; yaw left, pitch down).
Measure them on your car and edit the file. The TeslaCam values are rough guesses for a Model 3 / Y.
"""
import argparse
import datetime as dt
import json
import os
import re
import sys

TESLA_CAMS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")
TESLA_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})-(" + "|".join(TESLA_CAMS) + r")\.mp4$")
# rough starting values (not measured): mount and horizontal field of view per TeslaCam camera
TESLA_GUESS = {
    "front": (dict(x=2.0, y=0.0, z=1.35, yaw=0, pitch=2), 60),
    "back": (dict(x=-0.95, y=0.0, z=1.05, yaw=180, pitch=18), 120),
    "left_repeater": (dict(x=2.75, y=0.95, z=0.95, yaw=145, pitch=8), 80),
    "right_repeater": (dict(x=2.75, y=-0.95, z=0.95, yaw=-145, pitch=8), 80),
    "left_pillar": (dict(x=1.35, y=0.92, z=1.2, yaw=70, pitch=5), 80),
    "right_pillar": (dict(x=1.35, y=-0.92, z=1.2, yaw=-70, pitch=5), 80),
}
LAYOUTS = {  # name -> {camera: mount}; cameras not listed get no mount (only the first one may go without)
    "front": {},
    "ring3": {"front": dict(x=1.9, z=1.4, pitch=4), "left": dict(x=1.2, y=0.9, z=1.3, yaw=90, pitch=8),
              "right": dict(x=1.2, y=-0.9, z=1.3, yaw=-90, pitch=8)},
    "ring4": {"front": dict(x=1.9, z=1.4, pitch=4), "left": dict(x=1.2, y=0.9, z=1.3, yaw=90, pitch=8),
              "right": dict(x=1.2, y=-0.9, z=1.3, yaw=-90, pitch=8), "rear": dict(x=-0.9, z=1.2, yaw=180, pitch=6)},
}


def teslacam(folder, cams=None):
    """-> {camera: [{"path", "t"}]}: every clip of the folder (and its sub-folders), t = seconds from the first."""
    found = {}
    for root, _, files in os.walk(folder):
        for f in files:
            m = TESLA_RE.match(f)
            if m:
                ts = dt.datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S")
                found.setdefault(m.group(2), []).append((ts, os.path.abspath(os.path.join(root, f))))
    if not found:
        raise SystemExit(f"no TeslaCam clips (YYYY-MM-DD_HH-MM-SS-<camera>.mp4) under {folder}")
    t0 = min(ts for clips in found.values() for ts, _ in clips)
    out = {}
    for cam in TESLA_CAMS:
        if cam in found and (not cams or cam in cams):
            out[cam] = [{"path": p, "t": (ts - t0).total_seconds()} for ts, p in sorted(found[cam])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("teslacam")
    p.add_argument("folder")
    p.add_argument("--cams", default="", help="subset, e.g. front,left_repeater,right_repeater (front first)")
    p.add_argument("--cam-height", type=float, default=1.35, help="front camera above the road (m): measure it")
    p.add_argument("--out", required=True)
    p = sub.add_parser("files")
    p.add_argument("files", nargs="+", help="NAME=PATH (several paths for one camera: NAME=a.mp4,b.mp4)")
    p.add_argument("--layout", default="front", choices=list(LAYOUTS))
    p.add_argument("--hfov", type=float, default=90.0)
    p.add_argument("--cam-height", type=float, default=None)
    p.add_argument("--out", required=True)
    for q in sub.choices.values():
        q.add_argument("--speed", type=float, default=1.0, help="playback speed")
        q.add_argument("--loop", type=int, default=1)
    a = ap.parse_args()
    cams = []
    if a.cmd == "teslacam":
        clips = teslacam(a.folder, [c for c in a.cams.split(",") if c])
        for name, items in clips.items():
            mount, hfov = TESLA_GUESS[name]
            cams.append({"name": name, "source": items, "hfov": hfov, "mount": mount, "sync": "drive",
                         "speed": a.speed, "loop": bool(a.loop)})
        doc = ("TeslaCam clips played in step (tools/video_rig.py). The mounts and fields of view are ROUGH GUESSES "
               "for a Model 3 / Y, not measurements: measure each camera's position (x forward, y left, z up from "
               "the road below the rear axle; yaw left, pitch down) and calibrate them (tools/calibrate_camera.py) "
               "for a consistent map. The first camera drives the odometry.")
        cfg = {"_doc": doc, "cam_height": a.cam_height, "cameras": cams}
        print(", ".join(f"{c['name']}: {len(c['source'])} clips" for c in cams))
    else:
        layout = LAYOUTS[a.layout]
        for i, f in enumerate(a.files):
            name, _, paths = f.partition("=")
            items = [os.path.abspath(x) for x in paths.split(",")]
            missing = [x for x in items if not os.path.isfile(x)]
            if missing:
                raise SystemExit(f"not a file: {missing}")
            spec = {"name": name, "source": items if len(items) > 1 else items[0], "hfov": a.hfov, "sync": "drive",
                    "speed": a.speed, "loop": bool(a.loop)}
            if name in layout:
                spec["mount"] = layout[name]
            elif i > 0:
                print(f"warning: {name} has no mount in layout {a.layout}: add one, or it is not mapped", file=sys.stderr)
            cams.append(spec)
        cfg = {"_doc": "Video files of one drive played in step (tools/video_rig.py); mounts / fields of view are "
                       "starting values: measure and calibrate.", "cameras": cams}
        if a.cam_height:
            cfg["cam_height"] = a.cam_height
    json.dump(cfg, open(a.out, "w"), indent=1)
    print(f"-> {a.out}: python rt/live.py --config {a.out}")


if __name__ == "__main__":
    main()
