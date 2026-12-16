#!/usr/bin/env python3
"""Moving-object points -> tracked vehicles drawn as template models (like Tesla's visualisation), people kept as points.

  python tools/track_objects.py BUNDLE [--out DIR]       (DIR defaults to BUNDLE)

Per frame the object points (objects/fNNNNN.npz, minus our own car's hood / trunk) are split into clusters on a 2D
grid (0.3 m). Each cluster gets a footprint (PCA), height, body colour and a type: sedan / hatchback / suv / pickup /
van / boxtruck / bus, or bicycle / motorcycle. With YOLO class codes on the points (objects/*.npz "cls", written by
run.py --segment 1, see rv/segment.py) the class decides first (car vs truck vs bus vs two-wheeler) and the size only
picks the model within it; without them (older bundles) the size alone decides and two-wheelers stay as points.
People stay as points, also a cyclist's rider on top of the bicycle model.
Parked cars: vehicle points on cells that held vehicles for >= 1.5 s, pooled over the drive and cut into cars; one
is kept only if, whenever its spot was near us and in sight (no other vehicle on the line of sight), it was there
(>= 70 %) - the trail of a slow car is empty and visible once the car has moved on. Parked cars are shown the whole
drive. The other clusters are tracked, fragments joined; a track must travel >= 6 m at >= 2 m/s (a parked car's
points slide while we pass), and a place holds one vehicle at a time. Writes:
  DIR/tracks.json        {"types": [...], "tracks": [{id, type, scale, stretch, color, static}],
                          "frames": [[[track_id, x, y, z, yaw], ...] per frame]}
  DIR/objects_rest/fNNNNN.npz   the points that were not replaced (people, bikes, small things)
"""
import argparse
import json
import math
import os

import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rv.segment import CODE, CODE_NAMES  # noqa: E402

# template sizes (length, width, height) in metres, from the tevy.dev models in assets/traffic
TYPES = {"sedan": (5.05, 2.10, 1.47), "hatchback": (4.10, 2.03, 1.46), "suv": (4.65, 2.14, 1.70),
         "pickup": (5.30, 2.21, 1.82), "van": (5.95, 2.46, 2.55), "boxtruck": (5.80, 2.58, 3.08),
         "bus": (12.4, 2.89, 3.10), "bicycle": (1.87, 0.63, 1.15), "motorcycle": (2.05, 0.70, 1.09)}
TWO_WHEELERS = {"bicycle", "motorcycle"}


def class_vote(lab):
    """Share of each YOLO class among a cluster's points (codes >= 2; 0 and the old 'dynamic' code 1 do not vote),
    or None when too few points carry a class (old bundles, or a cluster YOLO hardly saw)."""
    if lab is None or not len(lab):
        return None
    known = lab[lab >= CODE["person"]]
    if len(known) < 40 or len(known) < 0.3 * len(lab):
        return None
    cnt = np.bincount(known, minlength=len(CODE_NAMES))
    return {CODE_NAMES[k]: float(cnt[k]) / len(known) for k in range(CODE["person"], len(CODE_NAMES)) if cnt[k]}


def classify(L, W, H, vote=None):
    big = max(L, W)
    if vote:
        g = vote.get
        two = g("bicycle", 0.0) + g("motorcycle", 0.0)
        car, truck, bus = g("car", 0.0), g("truck", 0.0), g("bus", 0.0)
        veh = car + truck + bus
        # a cyclist is bicycle + person points (the rider): the bike's share can stay well below one half
        if two >= 0.2 and two > veh and 1.0 <= big < 3.2 and H > 0.6:
            return "motorcycle" if g("motorcycle", 0.0) >= g("bicycle", 0.0) else "bicycle"
        if veh < 0.2:
            return None if H < 0.6 else "point"         # people (or a train): no template, stay as points
        if H < 0.6 or big < 1.0:
            return None
        if bus >= max(car, truck):
            return "bus" if big > 7.0 or H > 2.6 else "van"
        if truck > car:                                 # COCO 'truck': pickups, vans and box trucks
            if H > 2.35:
                return "boxtruck" if big > 4.5 else "van"
            return "van" if H > 1.95 else "pickup"
        if H > 1.95:                                    # COCO 'car': never a pickup (the old size rule's usual miss)
            return "van"
        if H > 1.6:
            return "suv"
        return "hatchback" if big < 3.9 and H > 1.3 else "sedan"
    if H < 0.6 or big < 1.0:
        return None if H < 0.6 else "point"            # noise / person-sized: keep as points
    if big < 2.6 and min(L, W) < 1.1:
        return "point"                                  # bike, motorbike, pedestrian group
    if H > 2.7 and big > 7.0:
        return "bus"
    if H > 2.35:
        return "boxtruck" if big > 4.5 else "van"
    if H > 1.95:
        return "van"
    if H > 1.6:
        return "pickup" if big > 5.2 else "suv"
    return "hatchback" if big < 3.9 and H > 1.3 else "sedan"


SMALL_CODES = [CODE["person"], CODE["bicycle"], CODE["motorcycle"]]


def clusters(xyz, ground, cell=0.3, lab=None):
    """Clusters of object points on a 2D grid -> list of index arrays. With class codes, vehicles and people /
    two-wheelers are clustered apart: a cyclist or a pedestrian right next to a car is not swallowed by the car."""
    if lab is None:
        return _clusters(xyz, ground, cell)
    small = np.isin(lab, SMALL_CODES)
    out = []
    for m in (~small, small):
        idx = np.nonzero(m)[0]
        if len(idx):
            out += [idx[s] for s in _clusters(xyz[idx], ground, cell)]
    return out


def _clusters(xyz, ground, cell=0.3):
    keep = (xyz[:, 2] > ground - 0.6) & (xyz[:, 2] < ground + 4.2)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return []
    p = xyz[idx]
    lo = p[:, :2].min(0)
    ij = ((p[:, :2] - lo) / cell).astype(np.int64)
    shape = ij.max(0) + 1
    if shape[0] * shape[1] > 4e7:
        return []
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1), structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    order = np.argsort(pl)
    bounds = np.searchsorted(pl[order], np.arange(1, n + 2))
    for k in range(n):
        sel = idx[order[bounds[k]:bounds[k + 1]]]
        if len(sel) >= 80:
            out.append(sel)
    return out


def describe(xyz, rgb, sel, ground):
    p = xyz[sel]
    z0 = min(float(np.percentile(p[:, 2], 2)), ground + 0.25)
    H = float(np.percentile(p[:, 2], 98)) - z0
    c = p[:, :2].mean(0)
    q = p[:, :2] - c
    ev, evec = np.linalg.eigh(q.T @ q / len(q))
    u = evec[:, 1]
    v = np.array([-u[1], u[0]])
    a, b = q @ u, q @ v
    a0, a1 = np.percentile(a, [3, 97])
    b0, b1 = np.percentile(b, [3, 97])
    L, W = a1 - a0, b1 - b0
    centre = c + u * (a0 + a1) / 2 + v * (b0 + b1) / 2
    band = (p[:, 2] > z0 + 0.35) & (p[:, 2] < z0 + 0.8 * max(H, 0.5))
    col = rgb[sel][band] if band.sum() > 20 else rgb[sel]
    return dict(c=centre, z0=z0, L=L, W=W, H=H, yaw=math.atan2(u[1], u[0]), col=np.median(col, 0), n=len(sel))


def split_long(ds, xyz_s, rgb_s, sel, ground):
    """A row of parked cars touching each other: cut along its long axis into car-length pieces."""
    n = int(round(ds["L"] / 5.0)) if ds["L"] > 6.5 and ds["W"] < 3.0 else 1
    if n <= 1:
        return [ds]
    u = np.array([math.cos(ds["yaw"]), math.sin(ds["yaw"])])
    a = (xyz_s[sel, :2] - ds["c"]) @ u
    edges = np.linspace(a.min(), a.max() + 1e-6, n + 1)
    out = []
    for k in range(n):
        part = sel[(a >= edges[k]) & (a < edges[k + 1])]
        if len(part) >= 80:
            out.append(describe(xyz_s, rgb_s, part, ground))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-gap", type=float, default=1.0, help="seconds a track may go unseen")
    ap.add_argument("--debug-frame", type=int, default=-1)
    a = ap.parse_args()
    out = a.out or a.bundle
    tl = json.load(open(os.path.join(a.bundle, "timeline.json")))
    frames = tl["frames"]
    ts = np.array([f["t"] for f in frames])
    pos = np.array([np.array(f["T_we"])[:2, 3] for f in frames])
    gr = np.array([f["ground"] for f in frames])
    fps = len(ts) / max(ts[-1] - ts[0], 1e-3)
    cell = 0.3
    car = tl.get("car") or {}
    car_L, car_W, car_ro = car.get("length", 4.65), car.get("width", 1.9), car.get("rear_overhang", 1.0)

    def ground_at(xy):
        return float(gr[np.argmin(((pos - xy) ** 2).sum(1))])

    # ---- pass 1: per frame vehicle clusters + an occupancy grid of vehicle cells
    data, labs = {}, {}
    for i, fr in enumerate(frames):
        if not fr.get("objects"):
            continue
        d = np.load(os.path.join(a.bundle, fr["objects"]))
        xyz, rgb = d["xyz"], d["rgb"]
        lab = d["cls"] if "cls" in d.files else None             # YOLO class code per point (rv/segment.py)
        Te = np.array(fr["T_we"])
        pe = (xyz - Te[:3, 3]) @ Te[:3, :3]                 # our own hood / trunk segmented as 'car': drop
        own = ((pe[:, 0] > -car_ro - 0.6) & (pe[:, 0] < car_L - car_ro + 0.6) & (np.abs(pe[:, 1]) < car_W / 2 + 0.5)
               & (pe[:, 2] < 2.0))
        xyz, rgb = xyz[~own], rgb[~own]
        lab = lab[~own] if lab is not None else None
        cl = []
        for sel in clusters(xyz, gr[i], lab=lab):
            ds = describe(xyz, rgb, sel, ground_at(xyz[sel[0], :2]))
            ty = classify(ds["L"], ds["W"], ds["H"], class_vote(lab[sel] if lab is not None else None))
            if ty not in (None, "point"):
                ds["type"], ds["sel"] = ty, sel
                cl.append(ds)
        data[i] = (xyz, rgb, cl)
        labs[i] = lab
    n_classified = sum(v is not None for v in labs.values())
    print(f"class codes on {n_classified} of {len(labs)} object frames"
          + ("" if n_classified else " (old bundle: types from size only; rebuild with run.py --segment 1)"))
    allxy = np.concatenate([v[0][np.concatenate([c["sel"] for c in v[2]]), :2] for v in data.values() if v[2]])
    lo = allxy.min(0) - 20
    gshape = tuple((np.ceil((allxy.max(0) + 20 - lo) / cell)).astype(int))

    # ---- pass 2: parked candidates: vehicle points on cells that held vehicles for >= 1.5 s, pooled over the drive
    count, cells_at = {}, {}
    for i, (xyz, rgb, cl) in data.items():
        ks = set()
        for c in cl:
            if c["type"] in TWO_WHEELERS:                    # parked models are cars only; a parked bike stays points
                continue
            ks |= set(map(tuple, np.floor((xyz[c["sel"], :2] - lo) / cell).astype(int)))
        cells_at[i] = ks
        for k_ in ks:
            count[k_] = count.get(k_, 0) + 1
    long_cells = {k_ for k_, n in count.items() if n >= 1.5 * fps}

    def occupied_share(c, cells):
        """Of the frames where this spot was near us (<= 18 m) and in sight, the share with vehicle points on it.
        Frames where nothing is there but another vehicle blocks the line of sight do not count (occluded).
        A parked car scores high; the trail of a slow car is empty and visible once it has moved on."""
        occ_n = empty_n = 0
        need = max(1, int(0.25 * len(cells)))
        for i in data:
            d = np.linalg.norm(pos[i] - c)
            if d > 18.0:
                continue
            if len(cells & cells_at[i]) >= need:
                occ_n += 1
                continue
            steps = np.linspace(0.0, max(0.0, 1 - 2.5 / max(d, 1e-3)), max(2, int(d / cell)))
            line = {tuple(v) for v in np.floor((pos[i][None] + steps[:, None] * (c - pos[i])[None] - lo) / cell).astype(int)}
            if (line & cells_at[i]) - cells:
                continue                                    # hidden behind another vehicle then
            empty_n += 1
        return occ_n / (occ_n + empty_n) if occ_n + empty_n >= 5 else 1.0

    def cells_of(xyz, sel):
        return set(map(tuple, np.floor((xyz[sel, :2] - lo) / cell).astype(int)))

    S_xyz, S_rgb, S_lab = [], [], []
    all_lab = all(v is not None for v in labs.values())
    for i, (xyz, rgb, cl) in data.items():
        for c in cl:
            if c["type"] in TWO_WHEELERS:
                continue
            sel = c["sel"]
            ij = np.floor((xyz[sel, :2] - lo) / cell).astype(int)
            sel = sel[np.array([tuple(v) in long_cells for v in ij], bool)] if len(sel) else sel
            if len(sel) > 1500:
                sel = sel[np.random.default_rng(i).choice(len(sel), 1500, replace=False)]
            S_xyz.append(xyz[sel])
            S_rgb.append(rgb[sel])
            if all_lab:
                S_lab.append(labs[i][sel])
    parked, parked_cells, n_trail = [], set(), 0
    if S_xyz:
        Sx, Sr = np.concatenate(S_xyz), np.concatenate(S_rgb)
        Sl = np.concatenate(S_lab) if all_lab and S_lab else None
        for sel in clusters(Sx, float(np.median(gr))):
            g = ground_at(Sx[sel[0], :2])
            ds = describe(Sx, Sr, sel, g)
            for part in split_long(ds, Sx, Sr, sel, g):
                u = np.array([math.cos(part["yaw"]), math.sin(part["yaw"])])
                q = Sx[sel, :2] - part["c"]
                inside = sel[(np.abs(q @ u) < part["L"] / 2 + 0.3) & (np.abs(q @ np.array([-u[1], u[0]])) < part["W"] / 2 + 0.3)]
                ty = classify(part["L"], part["W"], part["H"], class_vote(Sl[inside] if Sl is not None else None))
                if ty in (None, "point") or ty in TWO_WHEELERS:
                    continue
                cells = cells_of(Sx, inside)
                if occupied_share(part["c"], cells) < 0.7:
                    n_trail += 1                            # a slow car's trail: the tracker handles that car
                    continue
                part["type"], part["span"] = ty, (0, len(frames) - 1)
                parked.append(part)
                parked_cells |= cells
    grown = set()
    for (x_, y_) in parked_cells:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                grown.add((x_ + dx, y_ + dy))
    for i, (xyz, rgb, cl) in data.items():
        for c in cl:
            ks = np.floor((xyz[c["sel"], :2] - lo) / cell).astype(int)
            c["on_parked"] = float(np.mean([tuple(v) in grown for v in ks])) if len(ks) else 0.0

    if a.debug_frame >= 0 and a.debug_frame in data:
        Te = np.array(frames[a.debug_frame]["T_we"])
        for c in data[a.debug_frame][2]:
            p_ = (np.array([*c["c"], 0]) - Te[:3, 3]) @ Te[:3, :3]
            print(f"  frame {a.debug_frame} cluster x {p_[0]:6.1f} y {p_[1]:5.1f} L {c['L']:.1f} W {c['W']:.1f} "
                  f"H {c['H']:.1f} {c['type']:9s} on_parked {c['on_parked']:.2f} n {c['n']}")
    # ---- pass 4: moving clusters, tracked with their measured velocity
    os.makedirs(os.path.join(out, "objects_rest"), exist_ok=True)
    tracks, live, rest_n = [], [], 0
    for i in sorted(data):
        xyz, rgb, cl = data[i]
        lab = labs[i]
        rest = np.ones(len(xyz), bool)
        for c in cl:
            if c["type"] not in TWO_WHEELERS:                 # vehicle points: replaced by models
                rest[c["sel"]] = False                        # (two-wheelers: only once they are a track, see below)
        # movers: the vehicle points left after taking away the parked cars' spots, clustered again (a car driving
        # right next to a parked row is otherwise one cluster with the row)
        vsel = np.concatenate([c["sel"] for c in cl]) if cl else np.zeros(0, np.int64)
        if len(vsel):
            ij = np.floor((xyz[vsel, :2] - lo) / cell).astype(int)
            vsel = vsel[~np.array([tuple(v) in grown for v in ij], bool)]
        descs = []
        if len(vsel) >= 80:
            sub, subc = xyz[vsel], rgb[vsel]
            subl = lab[vsel] if lab is not None else None
            for sel in clusters(sub, gr[i], lab=subl):
                ds = describe(sub, subc, sel, ground_at(sub[sel[0], :2]))
                ty = classify(ds["L"], ds["W"], ds["H"], class_vote(subl[sel] if subl is not None else None))
                if ty not in (None, "point"):
                    ds["type"], ds["sel"] = ty, vsel[sel]
                    descs.append(ds)
        pairs = []
        for kk in live:
            tr = tracks[kk]
            j0, d0 = tr["obs"][-1]
            pred = d0["c"] + tr["vel"] * (ts[i] - ts[j0])
            for m, ds in enumerate(descs):
                dist = float(np.linalg.norm(ds["c"] - pred))
                if dist < 3.0:
                    pairs.append((dist, kk, m))
        used_t, used_d = set(), set()
        for dist, kk, m in sorted(pairs):
            if kk in used_t or m in used_d:
                continue
            used_t.add(kk)
            used_d.add(m)
            tr = tracks[kk]
            j0, d0 = tr["obs"][-1]
            v = (descs[m]["c"] - d0["c"]) / max(ts[i] - ts[j0], 1e-3)
            tr["vel"] = 0.7 * tr["vel"] + 0.3 * v if len(tr["obs"]) > 1 else v
            tr["obs"].append((i, descs[m]))
        for m, ds in enumerate(descs):
            if m not in used_d:
                tracks.append({"obs": [(i, ds)], "vel": np.zeros(2)})
                live.append(len(tracks) - 1)
        live = [kk for kk in live if ts[i] - ts[tracks[kk]["obs"][-1][0]] <= a.max_gap]
        extra = {"cls": lab[rest]} if lab is not None else {}
        np.savez(os.path.join(out, "objects_rest", f"f{i:05d}.npz"), xyz=xyz[rest], rgb=rgb[rest], **extra)
        rest_n += int(rest.sum())
    # road-level points that ride along with our car (rear-camera edge artefacts): not objects
    import shutil
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from clean_rest import clean
    shutil.rmtree(os.path.join(out, "objects_rest_raw"), ignore_errors=True)   # stale copy of an earlier run
    n_ghost, _ = clean(out, frames, backup=False, ref_dir=a.bundle)
    rest_n -= n_ghost

    def first_t(tr):
        return ts[tr["obs"][0][0]]

    def last_t(tr):
        return ts[tr["obs"][-1][0]]

    merged = []                                             # join fragments that continue one another
    for tr in sorted(tracks, key=first_t):
        best, best_d = None, 3.0
        for m in merged:
            gap = first_t(tr) - last_t(m)
            if 0 < gap <= 1.0:
                dist = float(np.linalg.norm(m["obs"][-1][1]["c"] + m["vel"] * gap - tr["obs"][0][1]["c"]))
                if dist < best_d:
                    best, best_d = m, dist
        if best is not None:
            best["obs"] += tr["obs"]
            best["vel"] = tr["vel"]
        else:
            merged.append({"obs": list(tr["obs"]), "vel": tr["vel"]})
    n_frag = len(tracks)
    tracks = merged

    res_tracks, per_frame = [], [[] for _ in frames]

    def add_track(ty, H, L, col, static, seen=10 ** 6):
        Lt, Wt, Ht = TYPES[ty]
        scale = float(np.clip(H / Ht, 0.85, 1.2))
        stretch = float(np.clip(L / (Lt * scale), 1.0, 1.25))
        if ty in TWO_WHEELERS:                              # the rider makes the cluster taller and longer: real size
            scale, stretch = 1.0, 1.0
        res_tracks.append({"id": len(res_tracks), "type": ty, "scale": round(scale, 3),
                           "stretch": round(stretch, 3),
                           "color": [int(v) for v in col], "static": static, "seen": seen})
        return len(res_tracks) - 1

    n_full = 0
    for ds in parked:
        c = ds["c"]
        kk = int(np.argmin(((pos - c) ** 2).sum(1)))
        Te = np.array(frames[kk]["T_we"])
        yaw = ds["yaw"] + (math.pi if math.cos(ds["yaw"] - math.atan2(Te[1, 0], Te[0, 0])) < 0 else 0.0)
        full = ds["span"] == (0, len(frames) - 1)
        n_full += full
        tid = add_track(ds["type"], ds["H"], max(ds["L"], ds["W"]), ds["col"], True, 10 ** 6 if full else 10 ** 5)
        for i in range(ds["span"][0], ds["span"][1] + 1):
            per_frame[i].append([tid, round(float(c[0]), 3), round(float(c[1]), 3), round(float(ds["z0"]), 3), round(yaw, 4)])
    n_moving = 0
    for tr in tracks:
        obs = tr["obs"]
        if len(obs) < 6:
            continue
        idx = np.array([j for j, _ in obs])
        C = np.array([d["c"] for _, d in obs])
        span_s = float(ts[idx[-1]] - ts[idx[0]])
        travel = float(np.linalg.norm(C[-1] - C[0]))
        if travel < 6.0 or travel / max(span_s, 1e-3) < 2.0:
            continue                                        # slides only while we pass: part of a parked car
        tys = {}
        for _, d in obs:
            tys[d["type"]] = tys.get(d["type"], 0) + d["n"]
        ty = max(tys, key=tys.get)
        H = float(np.percentile([d["H"] for _, d in obs], 80))
        L = float(np.percentile([max(d["L"], d["W"]) for _, d in obs], 90))
        col = np.median(np.array([d["col"] for _, d in obs]), 0)
        z0 = float(np.median([d["z0"] for _, d in obs]))
        tid = add_track(ty, H, L, col, False, len(obs))
        n_moving += 1
        tt = ts[idx]
        # centred moving average; the window shrinks symmetrically at the ends (a one-sided window there put the
        # model up to a metre behind / ahead of the vehicle in a track's first and last frames)
        Cs = np.array([C[j - h:j + h + 1].mean(0) for j in range(len(C)) for h in [min(5, j, len(C) - 1 - j)]])
        i0 = int(np.searchsorted(ts, tt[0]))
        i1 = min(len(frames) - 1, int(np.searchsorted(ts, tt[-1], side="right")) - 1)
        yaw_prev = None
        for i in range(i0, i1 + 1):
            x = float(np.interp(ts[i], tt, Cs[:, 0]))
            y = float(np.interp(ts[i], tt, Cs[:, 1]))
            ta, tb = max(ts[i] - 0.4, tt[0]), min(ts[i] + 0.4, tt[-1])
            dx = np.interp(tb, tt, Cs[:, 0]) - np.interp(ta, tt, Cs[:, 0])
            dy = np.interp(tb, tt, Cs[:, 1]) - np.interp(ta, tt, Cs[:, 1])
            yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.15 else (yaw_prev if yaw_prev is not None else obs[0][1]["yaw"])
            yaw_prev = yaw
            per_frame[i].append([tid, round(x, 3), round(y, 3), round(z0, 3), round(yaw, 4)])

    def dims(tid):
        t = res_tracks[tid]
        L, W, _ = TYPES[t["type"]]
        return L * t["scale"] * t["stretch"], W * t["scale"]

    dropped = 0                                             # one vehicle per place at any moment
    for i, ents in enumerate(per_frame):
        kept = []
        for e in sorted(ents, key=lambda e: -res_tracks[e[0]]["seen"]):
            Le, We = dims(e[0])
            clash = False
            for kp in kept:
                Lk, Wk = dims(kp[0])
                c, s_ = math.cos(kp[4]), math.sin(kp[4])
                dx, dy = e[1] - kp[1], e[2] - kp[2]
                if abs(c * dx + s_ * dy) < 0.7 * (Lk + Le) / 2 and abs(-s_ * dx + c * dy) < 0.7 * (Wk + We) / 2:
                    clash = True
                    break
            if clash:
                dropped += 1
                continue
            kept.append(e)
        per_frame[i] = kept
    json.dump({"types": {k_: list(v) for k_, v in TYPES.items()}, "tracks": res_tracks, "frames": per_frame},
              open(os.path.join(out, "tracks.json"), "w"))
    # two-wheelers that became tracks: their points go from objects_rest where the model now stands (the rider,
    # 'person' points, stays); the ones that did not (a bike standing still) were never taken out
    from clean_rest import box_mask
    info_ = {t["id"]: t for t in res_tracks}
    n_tw = 0
    for i, ents in enumerate(per_frame):
        tw = [e for e in ents if info_[e[0]]["type"] in TWO_WHEELERS]
        if not tw or not frames[i].get("objects"):
            continue
        rp = os.path.join(out, "objects_rest", os.path.basename(frames[i]["objects"]))
        if not os.path.exists(rp):
            continue
        d = dict(np.load(rp))
        if "cls" not in d:
            continue
        m = box_mask(d["xyz"], d["cls"], tw, info_, TYPES)
        if m.any():
            np.savez(rp, **{k_: v[~m] for k_, v in d.items()})
            n_tw += int(m.sum())
            rest_n -= int(m.sum())
    cnt = {}
    for t in res_tracks:
        cnt[t["type"]] = cnt.get(t["type"], 0) + 1
    if n_tw:
        print(f"two-wheelers: {n_tw} bike points replaced by models (riders kept as points)")
    print(f"{os.path.basename(os.path.normpath(a.bundle))}: {n_full} parked ({n_trail} slow-car trails rejected), "
          f"{n_moving} moving vehicles {cnt}; {n_frag} fragments joined into {len(tracks)}; {dropped} overlapping "
          f"placements dropped; {rest_n / max(len(frames), 1):.0f} rest points/frame ({n_ghost} ghost points "
          f"riding with our car dropped)")


if __name__ == "__main__":
    main()
