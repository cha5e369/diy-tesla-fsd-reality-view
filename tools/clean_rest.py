#!/usr/bin/env python3
"""Drop ghost points from objects_rest/ (the object points not replaced by vehicle models): points at road level that
stay at the same place relative to OUR car while we drive. They are not objects but an artefact of our own cameras (the
bottom edge of a rear camera, where the trunk / its shadow is segmented as an object and the depth puts it on the road a
few metres behind us); drawn every frame they form a dark wavy trail behind the car.

A rest point goes when it is low (< --max-h above the road) and its cell in our car's frame (0.5 m grid) holds low
object points in at least --persist of the frames of the 1.5 s before or of the 1.5 s after, while we move at least 1 m
in that window (standing still, everything is fixed relative to us). The cells are counted on ALL object points of the
bundle (objects/): there the artefact is in nearly every frame, while in objects_rest it flickers (in some frames the
tracker took it into a vehicle cluster). Real things at road level drift through our frame as we drive and stay.

With BUNDLE/tracks.json, leftover points inside a vehicle's box (+0.3 m) at that frame go as well: they are pieces of
the car the tracker did not take (it is drawn as a model). In a bicycle's or motorcycle's box only points that YOLO did
not call 'person' go (the rider stays as points), and only where the points carry class codes ("cls"). Run it again
after tools/verify_tracks.py or tools/align_parked.py.

  python tools/clean_rest.py BUNDLE            (BUNDLE/objects_rest/*.npz rewritten; originals in objects_rest_raw/)
Also run by tools/track_objects.py after it writes objects_rest/."""
import argparse
import json
import os
import shutil
from collections import Counter

import numpy as np

CELL = 0.5
TWO_WHEELERS = {"bicycle", "motorcycle"}
PERSON = 2                                  # rv/segment.py CODE["person"]


def box_mask(xyz, cls, ents, info, types):
    """Points of one frame inside the boxes (+0.3 m) of these tracks.json entries [id, x, y, z, yaw] -> bool mask.
    types: type -> (L, W, H). In a two-wheeler's box the rider stays: only points whose class code is not 'person'
    go, and none at all without class codes (cls None)."""
    m = np.zeros(len(xyz), bool)
    if not len(xyz):
        return m
    for e in ents:
        t = info[e[0]]
        two = t["type"] in TWO_WHEELERS
        if two and cls is None:
            continue
        L, W, H = (v * t["scale"] for v in types[t["type"]])
        L *= t.get("stretch", 1.0)
        c, s_ = np.cos(e[4]), np.sin(e[4])
        dx, dy = xyz[:, 0] - e[1], xyz[:, 1] - e[2]
        u, v = c * dx + s_ * dy, -s_ * dx + c * dy
        inb = (np.abs(u) < L / 2 + 0.3) & (np.abs(v) < W / 2 + 0.3) & (xyz[:, 2] > e[3] - 0.2) & (xyz[:, 2] < e[3] + H + 0.8)
        if two:
            inb &= cls != PERSON
        m |= inb
    return m


def ghost_masks(frames, ref, pts, max_h=0.5, persist=0.6, window=1.5, min_move=2.0):
    """frames: timeline frames (t, T_we, ground); ref: per frame (N,3) world xyz of all object points (or None), the
    cells are counted on these; pts: per frame (M,3) points to judge -> per frame bool mask of pts to drop."""
    ts = np.array([f["t"] for f in frames])
    pos = np.array([np.array(f["T_we"])[:3, 3] for f in frames])
    gr = np.array([f["ground"] for f in frames])
    sub = np.arange(0, len(frames), 3)

    def ego_cells(i, xyz):
        """xyz in frame i -> (cells in our car's frame, low mask)"""
        if xyz is None or not len(xyz):
            return np.zeros((0, 2), int), np.zeros(0, bool)
        T = np.array(frames[i]["T_we"])
        p = (xyz - T[:3, 3]) @ T[:3, :3]
        near = sub[np.argmin(((xyz[:, None, :2] - pos[None, sub, :2]) ** 2).sum(-1), 1)]
        lo = (xyz[:, 2] - gr[near] < max_h) & (np.abs(p[:, 0]) < 25) & (np.abs(p[:, 1]) < 12)
        return np.floor(p[:, :2] / CELL).astype(int), lo

    occ = []
    for i in range(len(frames)):
        c, lo = ego_cells(i, ref[i])
        occ.append(set(map(tuple, c[lo])))
    cells, low = zip(*[ego_cells(i, pts[i]) for i in range(len(frames))])
    out = []
    for i in range(len(frames)):
        m = np.zeros(len(low[i]), bool)
        bad = set()
        if low[i].any():                      # the window before and the one after: a ghost that starts (or ends) at
            for w in (np.nonzero((ts >= ts[i] - window) & (ts <= ts[i]))[0],    # this frame is caught by one of them
                      np.nonzero((ts >= ts[i]) & (ts <= ts[i] + window))[0]):
                if len(w) < 4 or np.linalg.norm(pos[w[-1], :2] - pos[w[0], :2]) < min_move / 2:
                    continue
                cnt = Counter(c for j in w for c in occ[j])
                bad |= {c for c, k in cnt.items() if k >= persist * len(w)}
        if bad:
            bad |= {(x + dx, y + dy) for x, y in bad for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
            m = low[i] & np.array([tuple(c) in bad for c in cells[i]], bool)
        out.append(m)
    return out


def clean(bundle, frames, backup=True, ref_dir=None, **kw):
    """Rewrite bundle/objects_rest/*.npz without the ghost points -> (points dropped, points kept). ref_dir: the
    bundle whose objects/ the frames point to (default: bundle)."""
    rd = os.path.join(bundle, "objects_rest")
    names = [os.path.basename(f["objects"]) if f.get("objects") else None for f in frames]
    if backup:
        bd = os.path.join(bundle, "objects_rest_raw")
        if not os.path.isdir(bd):
            shutil.copytree(rd, bd)
        rd_in = bd
    else:
        rd_in = rd
    data = [np.load(os.path.join(rd_in, n)) if n else None for n in names]
    ref = []
    for f in frames:
        src = os.path.join(ref_dir or bundle, f["objects"]) if f.get("objects") else ""
        ref.append(np.load(src)["xyz"][::3] if os.path.exists(src) else None)
    masks = ghost_masks(frames, ref, [d["xyz"] if d is not None else None for d in data], **kw)
    tp = os.path.join(bundle, "tracks.json")
    if os.path.exists(tp):                # pieces of a vehicle the tracker left over: the car is drawn as a model
        tr = json.load(open(tp))
        info = {t["id"]: t for t in tr["tracks"]}
        for i, d in enumerate(data):
            if d is None or i >= len(tr["frames"]) or not len(d["xyz"]):
                continue
            cls = d["cls"] if "cls" in d.files else None
            masks[i] |= box_mask(d["xyz"], cls, tr["frames"][i], info, tr["types"])
    gone = kept = 0
    for n, d, m in zip(names, data, masks):
        if n is None:
            continue
        extra = {"cls": d["cls"][~m]} if "cls" in d.files else {}           # YOLO class codes, if the bundle has them
        np.savez(os.path.join(rd, n), xyz=d["xyz"][~m], rgb=d["rgb"][~m], **extra)
        gone += int(m.sum())
        kept += int((~m).sum())
    return gone, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--max-h", type=float, default=0.5)
    ap.add_argument("--persist", type=float, default=0.6)
    a = ap.parse_args()
    frames = json.load(open(os.path.join(a.bundle, "timeline.json")))["frames"]
    gone, kept = clean(a.bundle, frames, max_h=a.max_h, persist=a.persist)
    print(f"ghost points dropped: {gone} ({gone / max(gone + kept, 1) * 100:.1f} %), kept {kept}")


if __name__ == "__main__":
    main()
