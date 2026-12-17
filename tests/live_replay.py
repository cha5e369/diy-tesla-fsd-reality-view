"""Recorded drives and video files as live sources.

  python tests/live_replay.py [--part sync|rig|models|all]

  sync    video files of three cameras on one PlaybackClock (tools/synth_to_rig.py --video: every frame carries
          its index; one camera split in two clips): frames of the same instant get the same time on every
          camera; each camera keeps the recording's pace; the split camera plays on across its clips.
  rig     a rig folder rendered from the synthetic street with true depth and classes, replayed by
          rt/live.py --replay rig:DIR: frames at the recording's pace with the cameras in step, the odometry
          against the rig's true poses, classes on the map, things in the scene.
  models  the same videos through rt/live.py --config (tools/video_rig.py) with the untrained depth and semantic
          networks (hf-random: no download): the network paths run on every camera, in step. Plumbing only.
"""
import argparse
import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_semantic import align, client, free_port  # noqa: E402
from rv.live.camera import OpenCVSource, PlaybackClock  # noqa: E402
from rv.live.semantics import SEM  # noqa: E402
from rv.live.synthetic import SyntheticWorld  # noqa: E402
from synth_to_rig import read_stamp  # noqa: E402

VID, RIG = "/tmp/live_replay_videos", "/tmp/live_replay_rig"
OK = [True]


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    OK[0] &= bool(cond)


def render(out, seconds, extra):
    if os.path.exists(os.path.join(out, "done")):
        return
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "synth_to_rig.py"), "--out", out, "--seconds",
                    str(seconds), "--cams", "front,left,right"] + extra, check=True, stdout=subprocess.DEVNULL)
    open(os.path.join(out, "done"), "w").close()


def part_sync():
    print("== video files in step")
    render(VID, 8, ["--video", "--split", "left", "--no-images"])
    clock = PlaybackClock(3)
    srcs = [OpenCVSource("front", os.path.join(VID, "front.avi"), loop=False, clock=clock),
            OpenCVSource("left", [{"path": os.path.join(VID, "left_part1.avi"), "t": 0.0},
                                  {"path": os.path.join(VID, "left_part2.avi"), "t": 4.0}], loop=False, clock=clock),
            OpenCVSource("right", os.path.join(VID, "right.avi"), loop=False, clock=clock)]
    for s in srcs:
        s.start()
    seen = {s.name: [] for s in srcs}
    last = {s.name: 0 for s in srcs}
    t_end = time.monotonic() + 9.0
    while time.monotonic() < t_end:
        for s in srcs:
            f = s.slot.latest()
            if f is not None and f.seq != last[s.name]:
                last[s.name] = f.seq
                seen[s.name].append((read_stamp(f.rgb()), f.t))
        time.sleep(0.003)
    for s in srcs:
        s.stop()
    by_k = {}
    for name, fr in seen.items():
        for k, t in fr:
            by_k.setdefault(k, {})[name] = t
    common = [v for v in by_k.values() if len(v) == 3]
    spread = [max(v.values()) - min(v.values()) for v in common]
    check(len(common) > 60 and max(spread) < 0.005, f"{len(common)} instants seen by all three cameras; the times of "
          f"one instant differ by at most {max(spread) * 1e3 if spread else float('nan'):.2f} ms")
    for name, fr in seen.items():
        ks = np.array([k for k, _ in fr])
        ts = np.array([t for _, t in fr])
        pace = np.abs(np.diff(ts) - np.diff(ks) * 0.1).max() if len(ts) > 1 else 1.0
        check(np.all(np.diff(ks) > 0) and pace < 0.002, f"{name}: {len(ks)} frames in order (stamps {ks[0]}..{ks[-1]}), "
              f"timed to the recording within {pace * 1e3:.2f} ms")
    lk = [k for k, _ in seen["left"]]
    check(any(k < 40 for k in lk) and any(k >= 41 for k in lk) and max(np.diff(lk)) <= 2,
          f"left plays on across its two clips (largest step {max(np.diff(lk))} frames: OpenCV may skip a clip's "
          f"first frame)")


def run_server(args, seconds, log):
    port = free_port()
    cmd = [sys.executable, os.path.join(ROOT, "rt", "live.py"), "--port", str(port), "--host", "127.0.0.1",
           "--preset", "cpu", "--max-kbps", "100000"] + args
    logf = open(log, "w")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    out = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.3)
        asyncio.run(client(port, seconds, out))
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
    return out


def part_rig():
    print("== a recorded drive (rig folder with true depth and classes) replayed")
    render(RIG, 16, ["--depth", "--sem"])
    out = run_server(["--replay", f"rig:{RIG}"], 17, "/tmp/live_replay_rig.log")
    log = open("/tmp/live_replay_rig.log").read()
    check("depth gt" in log and "classes gt" in log, "depth and classes from the rig's ground truth (auto)")
    fr = [f for f in out.get("frames", []) if f.get("T")]
    check(len(fr) > 100, f"{len(fr)} frames with a pose")
    if not fr:
        print(log[-2000:])
        return
    span = fr[-1]["t"] - fr[0]["t"]
    check(abs((len(fr) - 1) / max(span, 1e-6) - 10) < 1.5, f"{(len(fr) - 1) / max(span, 1e-6):.1f} frames/s (recording: 10)")
    sync = [f["sync_ms"] for f in fr]
    check(np.median(sync) < 1.0 and len(fr[-1]["cams"]) == 3, f"cameras in step: spread of their times median "
          f"{np.median(sync):.2f} ms, max {max(sync):.1f} ms")
    p0, p1 = np.array(fr[0]["T"]).reshape(3, 4)[:, 3], np.array(fr[-1]["T"]).reshape(3, 4)[:, 3]
    dist = float(np.linalg.norm(p1[:2] - p0[:2]))
    err = fr[-1].get("gt_err_m")
    check(err is not None and err < 0.04 * dist + 0.3, f"odometry vs the rig's true poses: {err} m after {dist:.0f} m")
    # the rig's poses start at its first frame: back to the synthetic world for the truth
    origin = np.array(json.load(open(os.path.join(RIG, "rig.json")))["origin"])
    to_rig = align(fr[-1])
    world = SyntheticWorld()
    chunk = out["hello"]["chunk"]
    P, S = [], []
    for (cx, cy, cz), (q, sm) in out["chunks"].items():
        if sm is not None:
            P.append(q.astype(np.float64) / 1000 + np.array([cx, cy, cz]) * chunk)
            S.append(sm)
    P = to_rig(np.concatenate(P)) + origin
    S = np.concatenate(S)
    ego = to_rig(p1[None])[0] + origin
    near = np.linalg.norm(P[:, :2] - ego[:2], axis=1) < 25
    truth = world.semantic_at(P[near], tol=0.45)
    known = (truth > 0) & (S[near] > 0)
    paint = lambda v: np.where(v == SEM["lane_marking"], SEM["road"], v)       # noqa: E731
    acc = float(np.mean(paint(S[near][known]) == paint(truth[known])))
    check(acc > 0.9, f"map classes within 25 m: {acc * 100:.1f} % right ({known.sum():,} points)")
    sc = out["scenes"][-1][0] if out["scenes"] else {"items": [], "counts": {}}
    posts = [it for it in sc["items"] if it["kind"] in ("pole", "traffic_sign", "traffic_light", "tree")]
    gt = [e for e in world.static_entities(ego[0] - 25, ego[0] + 3) if e["kind"] in ("pole", "traffic_sign",
                                                                                      "traffic_light", "tree")]
    found = 0
    for e in gt:
        for it in posts:
            p = to_rig(np.array([[it["x"], it["y"], 0.0]]))[0] + origin
            if it["kind"] == e["kind"] and math.hypot(p[0] - e["x"], p[1] - e["y"]) < 2.0:
                found += 1
                break
    check(found >= 0.75 * max(len(gt), 1), f"scene from the replay: {found}/{len(gt)} poles, signs, lights and trees "
          f"around the car found; counts {sc['counts']}")


def part_models():
    print("== the same videos through rt/live.py with the (untrained) depth and semantic networks")
    render(VID, 8, ["--video", "--split", "left", "--no-images"])
    cfg = "/tmp/live_replay_videos.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "video_rig.py"), "files",
                    f"front={VID}/front.avi", f"left={VID}/left_part1.avi,{VID}/left_part2.avi",
                    f"right={VID}/right.avi", "--layout", "ring3", "--cam-height", "1.4", "--out", cfg],
                   check=True, stdout=subprocess.DEVNULL)
    c = json.load(open(cfg))
    check(all(x.get("sync") == "drive" for x in c["cameras"]) and isinstance(c["cameras"][1]["source"], list),
          "tools/video_rig.py: one sync group, the split camera as a playlist")
    out = run_server(["--config", cfg, "--depth", "hf-random", "--sem", "hf-random", "--sem-cams", "3"], 25,
                     "/tmp/live_replay_models.log")
    log = open("/tmp/live_replay_models.log").read()
    fr = [f for f in out.get("frames", []) if f.get("T")]
    check(len(fr) > 5, f"{len(fr)} frames processed with the networks on the CPU")
    if fr:
        names = {n for f in fr for n in f.get("sem_cams", [])}
        check(names == {"front", "left", "right"}, f"classes computed for {sorted(names)}")
        check(np.median([f["sync_ms"] for f in fr]) < 1.0, f"cameras in step: median spread "
              f"{np.median([f['sync_ms'] for f in fr]):.2f} ms (max {max(f['sync_ms'] for f in fr):.1f})")
        check(out["hello"]["sem"] and "untrained SegFormer" in log, "semantic backend: the untrained SegFormer-B0")
    if not fr:
        print(log[-2500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["sync", "rig", "models", "all"])
    a = ap.parse_args()
    for name, fn in (("sync", part_sync), ("rig", part_rig), ("models", part_models)):
        if a.part in (name, "all"):
            fn()
    print("PASS" if OK[0] else "FAILED")
    sys.exit(0 if OK[0] else 1)


if __name__ == "__main__":
    main()
