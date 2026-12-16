"""Online vehicle tracker for the live view: the moving-object points of each frame -> vehicles drawn as template
models (the offline tools/track_objects.py, made incremental).

Per frame: the points are clustered (vehicles apart from people / two-wheelers when class codes are present), each
cluster gets a footprint, height, colour and a type (YOLO class first, size within it); clusters are matched to
the tracks by distance to their constant-velocity prediction. A track is shown after a few hits, coasts through
short misses, and its heading follows its motion (or the cluster's long axis when it stands still). A vehicle that
stands still for a while (a parked car) is kept for `parked_keep` seconds after it leaves the cameras' view, so the
street behind the car does not empty out.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
from track_objects import TWO_WHEELERS, TYPES, class_vote, classify, clusters, describe  # noqa: E402

PERSON = 2


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LiveTracker:
    def __init__(self, assoc=3.0, max_gap=0.8, min_hits=3, pos_alpha=0.55, vel_alpha=0.35, parked_keep=20.0,
                 radius=80.0):
        self.assoc, self.max_gap, self.min_hits = assoc, max_gap, min_hits
        self.pos_alpha, self.vel_alpha, self.parked_keep, self.radius = pos_alpha, vel_alpha, parked_keep, radius
        self.tracks = {}
        self.next_id = 1

    def reset(self):
        self.tracks = {}

    def update(self, t, xyz, rgb, lab, ground, ego_xy=None):
        """xyz (N, 3) float world points of moving things this frame, rgb (N, 3) uint8, lab (N,) class codes or
        None, ground = road height. Returns (tracks for the client, bool mask of the points still to draw as
        points: everything except the vehicles now drawn as models; a two-wheeler's rider stays)."""
        rest = np.ones(len(xyz), bool)
        dets = []
        if len(xyz) >= 80:
            for sel in clusters(xyz, ground, lab=lab):
                ds = describe(xyz, rgb, sel, ground)
                ty = classify(ds["L"], ds["W"], ds["H"], class_vote(lab[sel]) if lab is not None else None)
                if ty in (None, "point"):
                    continue
                ds["type"], ds["sel"] = ty, sel
                dets.append(ds)
        for tr in self.tracks.values():
            tr["pred"] = tr["c"] + tr["v"] * (t - tr["t"])
        pairs = []
        for tid, tr in self.tracks.items():
            gate = self.assoc + 0.3 * float(np.linalg.norm(tr["v"])) * min(t - tr["t"], 1.0)
            for j, d in enumerate(dets):
                dist = float(np.linalg.norm(d["c"] - tr["pred"]))
                if dist < gate:
                    pairs.append((dist, tid, j))
        used_t, used_d = set(), set()
        for dist, tid, j in sorted(pairs):
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            self._update(self.tracks[tid], dets[j], t)
        for j, d in enumerate(dets):
            if j not in used_d:
                self.tracks[self.next_id] = self._new(d, t)
                self.next_id += 1
        out = []
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            gap = t - tr["last"]
            parked = tr["hits"] >= 8 and tr["still_t"] > 1.5
            far = ego_xy is not None and float(np.linalg.norm(tr["c"][:2] - ego_xy)) > self.radius
            if far or gap > (self.parked_keep if parked else self.max_gap):
                del self.tracks[tid]
                continue
            if tr["hits"] < self.min_hits:
                continue
            if tr["det_t"] == t and tr["det_sel"] is not None:          # points now drawn as the model
                sel = tr["det_sel"]
                if max(tr["types"], key=tr["types"].get) in TWO_WHEELERS and lab is not None:
                    sel = sel[lab[sel] != PERSON]
                rest[sel] = False
            out.append(self._export(tid, tr, t))
        return out, rest

    def _new(self, d, t):
        return {"c": d["c"].astype(np.float64), "v": np.zeros(2), "z0": d["z0"], "H": d["H"], "L": max(d["L"], d["W"]),
                "yaw": d["yaw"], "col": np.asarray(d["col"], np.float64), "types": {d["type"]: d["n"]},
                "t": t, "last": t, "hits": 1, "still_t": 0.0, "det_t": t, "det_sel": d["sel"]}

    def _update(self, tr, d, t):
        dt = max(t - tr["t"], 1e-3)
        pred = tr["c"] + tr["v"] * dt
        v_meas = (d["c"] - tr["c"]) / dt
        tr["v"] = v_meas if tr["hits"] == 1 else tr["v"] + self.vel_alpha * (v_meas - tr["v"])
        tr["c"] = pred + self.pos_alpha * (d["c"] - pred)
        tr["z0"] += 0.3 * (d["z0"] - tr["z0"])
        tr["H"] += 0.2 * (d["H"] - tr["H"])
        tr["L"] = max(tr["L"] * 0.97, max(d["L"], d["W"]))           # partial views: keep the longest recent extent
        tr["col"] += 0.15 * (np.asarray(d["col"], np.float64) - tr["col"])
        tr["types"][d["type"]] = tr["types"].get(d["type"], 0) + d["n"]
        speed = float(np.linalg.norm(tr["v"]))
        if speed > 1.5:
            target = math.atan2(tr["v"][1], tr["v"][0])
        else:                                                        # standing: the long axis, the side nearest before
            target = d["yaw"] if abs(_wrap(d["yaw"] - tr["yaw"])) <= math.pi / 2 else _wrap(d["yaw"] + math.pi)
        tr["yaw"] = _wrap(tr["yaw"] + 0.35 * _wrap(target - tr["yaw"]))
        tr["still_t"] = tr["still_t"] + dt if speed < 0.6 else 0.0
        tr["t"] = tr["last"] = t
        tr["hits"] += 1
        tr["det_t"], tr["det_sel"] = t, d["sel"]

    def _export(self, tid, tr, t):
        ty = max(tr["types"], key=tr["types"].get)
        Lt, _, Ht = TYPES[ty]
        scale = float(np.clip(tr["H"] / Ht, 0.85, 1.2))
        stretch = float(np.clip(tr["L"] / (Lt * scale), 1.0, 1.25))
        if ty in TWO_WHEELERS:
            scale, stretch = 1.0, 1.0
        moving = float(np.linalg.norm(tr["v"])) > 0.6
        c = tr["c"] + (tr["v"] * min(t - tr["t"], 0.5) if moving else 0.0)   # coasting: keep moving
        return {"id": int(tid), "type": ty, "x": round(float(c[0]), 3), "y": round(float(c[1]), 3),
                "z": round(float(tr["z0"]), 3), "yaw": round(float(tr["yaw"]), 4), "scale": round(scale, 3),
                "stretch": round(stretch, 3), "color": [int(v) for v in np.clip(tr["col"], 0, 255)],
                "speed": round(float(np.linalg.norm(tr["v"])), 2), "moving": bool(moving)}
