"""Test for tools/track_objects.py with YOLO class codes, no GPU and no dataset needed.

A synthetic bundle (same format as run.py --bundle): our car drives down a street for 5 s; around it a parked car, a
tall car (SUV size, YOLO 'car'), an oncoming pickup (YOLO 'truck'), a cyclist (bicycle points + rider 'person'
points) and a pedestrian standing on the sidewalk. Runs the tracker twice, with the class codes ("cls" in
objects/*.npz) and without them (an older bundle), and checks the types and what stays as points.

  python tests/track_synth.py [--keep DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from rv.segment import CODE  # noqa: E402
from web3d_synth import VO, box_surface  # noqa: E402


def make_bundle(out, with_cls, frames=60, fps=12.0):
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(out, "objects"), exist_ok=True)
    tl = []
    for i in range(frames):
        t = i / fps
        ex = 2.0 + 9.0 * t                                          # our car, 9 m/s along +x in the right lane
        T = [[1.0, 0, 0, ex], [0, 1.0, 0, -1.8], [0, 0, 1.0, 0.0], [0, 0, 0, 1.0]]
        parts = [                                                   # (centre, size, colour, class)
            ((60.0, -4.2, 0.73), (4.4, 1.8, 1.45), (40, 90, 170), "car"),             # parked at the kerb
            ((ex + 14 - 1.0 * t, -1.8, 0.88), (5.3, 2.05, 1.75), (30, 30, 34), "car"),  # tall car ahead: an SUV
            ((80 - 6.0 * t, 1.8, 0.91), (5.3, 2.1, 1.82), (200, 200, 205), "truck"),    # oncoming pickup
            ((20 + 5.0 * t, -4.0, 0.55), (1.8, 0.5, 1.0), (20, 160, 60), "bicycle"),    # cyclist: the bike ...
            ((20 + 5.0 * t, -4.0, 1.45), (0.5, 0.4, 0.8), (230, 120, 40), "person"),    # ... and its rider
            ((45.0, -6.5, 1.0), (0.5, 0.4, 1.7), (120, 60, 160), "person"),            # pedestrian, standing
        ]
        P, C, K = [], [], []
        for c, s, col, cls in parts:
            p = box_surface(c, s, VO)
            p = p[p[:, 2] > 0.02]                                   # no floor face (the cameras do not see it)
            P.append(p)
            C.append(np.tile(np.array(col, np.uint8), (len(p), 1)))
            K.append(np.full(len(p), CODE[cls], np.uint8))
        P = np.concatenate(P) + rng.normal(0, 0.004, (sum(len(p) for p in P), 3)).astype(np.float32)
        d = {"xyz": P.astype(np.float32), "rgb": np.concatenate(C)}
        if with_cls:
            d["cls"] = np.concatenate(K)
        name = f"objects/f{i:05d}.npz"
        np.savez(os.path.join(out, name), **d)
        tl.append({"t": t, "T_we": T, "ground": 0.0, "objects": name, "front": None})
    json.dump({"title": "track synth", "fps": fps, "obj_voxel": VO,
               "car": {"length": 4.65, "width": 1.9, "height": 1.47, "rear_overhang": 1.0}, "frames": tl},
              open(os.path.join(out, "timeline.json"), "w"))


def run_tracker(bundle):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "track_objects.py"), bundle],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr)
        raise SystemExit("track_objects.py failed")
    return json.load(open(os.path.join(bundle, "tracks.json")))


def types_of(tr, static):
    return sorted(t["type"] for t in tr["tracks"] if t["static"] == static)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default="", help="write the bundles here instead of a temporary folder")
    a = ap.parse_args()
    base = a.keep or tempfile.mkdtemp(prefix="track_synth_")
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg)
        ok &= bool(cond)

    # ---- with class codes
    b = os.path.join(base, "with_cls")
    shutil.rmtree(b, ignore_errors=True)
    make_bundle(b, True)
    tr = run_tracker(b)
    moving, parked = types_of(tr, False), types_of(tr, True)
    print(f"  moving {moving}  parked {parked}")
    check("bicycle" in moving, "the cyclist is a bicycle track")
    check("suv" in moving, "the tall 'car' is an SUV")
    check(moving.count("pickup") == 1, "only the YOLO 'truck' is a pickup")
    check(parked == ["sedan"], "the parked car is a parked sedan")
    bike = next(t for t in tr["tracks"] if t["type"] == "bicycle")
    check(bike["scale"] == 1.0 and bike["stretch"] == 1.0, "the bicycle model keeps its real size")
    # objects_rest at a frame where the bicycle is drawn: rider and pedestrian stay, the bike points are gone
    k = next(i for i, ents in enumerate(tr["frames"]) if any(e[0] == bike["id"] for e in ents))
    rest = np.load(os.path.join(b, "objects_rest", f"f{k:05d}.npz"))
    cls = rest["cls"]
    check((cls == CODE["person"]).sum() > 500, f"frame {k}: people stay as points ({(cls == CODE['person']).sum()})")
    check((cls == CODE["bicycle"]).sum() < 30, f"frame {k}: bike points replaced by the model "
                                               f"({(cls == CODE['bicycle']).sum()} left)")
    e = next(e for e in tr["frames"][k] if e[0] == bike["id"])
    near = np.linalg.norm(rest["xyz"][:, :2] - np.array(e[1:3]), axis=1) < 1.0
    check(near.sum() > 100 and (cls[near] == CODE["person"]).all(), "the rider is still on the bike")
    # clean_rest.py (run after verify_tracks.py in REPRODUCE.md) keeps the rider too
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "clean_rest.py"), b], capture_output=True, text=True)
    check(r.returncode == 0, "clean_rest.py runs on it")
    rest2 = np.load(os.path.join(b, "objects_rest", f"f{k:05d}.npz"))
    near2 = np.linalg.norm(rest2["xyz"][:, :2] - np.array(e[1:3]), axis=1) < 1.0
    check("cls" in rest2.files and near2.sum() == near.sum(), "clean_rest.py keeps the rider and the class codes")

    # ---- the same drive without class codes (an older bundle): the size rules as before
    b0 = os.path.join(base, "no_cls")
    shutil.rmtree(b0, ignore_errors=True)
    make_bundle(b0, False)
    tr0 = run_tracker(b0)
    moving0 = types_of(tr0, False)
    print(f"  moving {moving0}  parked {types_of(tr0, True)}")
    check(not any(t in moving0 for t in ("bicycle", "motorcycle")), "without codes the cyclist stays as points")
    check(moving0.count("pickup") == 2, "without codes the tall car is also a pickup (the old miss)")

    if not a.keep:
        shutil.rmtree(base, ignore_errors=True)
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
