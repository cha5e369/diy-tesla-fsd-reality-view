#!/usr/bin/env python3
"""Check every vehicle of tracks.json against the drive itself; drop, move and relabel the wrong ones.

  python tools/verify_tracks.py BUNDLE [--kind av2 --src LOG] [--labels FILE ...]

1. Our own path: nothing can be parked where we drove; a moving vehicle cannot be where we are at that moment.
2. The photos (with --src): SegFormer vehicle masks of the photos where the box should be seen (<= 28 m, in front).
   Parked cars are moved (up to 2 m along / across) to where their projected box is best covered by vehicle pixels
   (their centre is biased by partial views, which pushed many into shop fronts); the coverage is the photo score.
3. The map: a box full of fused map points is in a wall; it stays only if the photos are sure it is a vehicle.
4. Labels from a visual check (tools/vehicle_sheets.py + a vision model; JSON list of {id, vehicle, type, color,
   confidence}) override the rest: non-vehicles go, vehicles stay with the labelled type and paint colour.
The original is kept as tracks_raw.json; re-running starts from it.
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def box_corners(x, y, z, yaw, L, W, H):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * dx - s * dy, y + s * dx + c * dy, z + dz]
                     for dx in (-L / 2, L / 2) for dy in (-W / 2, W / 2) for dz in (0.0, H)])


class Occupancy:
    """Fused map points on a 0.25 m 3D grid: how many cells inside a box hold map points."""

    def __init__(self, xyz, cell=0.25):
        self.cell = cell
        self.lo = xyz.min(0) - 1
        ijk = np.floor((xyz - self.lo) / cell).astype(np.int64)
        self.shape = ijk.max(0) + 2
        self.g = np.zeros(self.shape, bool)
        self.g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    def share(self, x, y, z, yaw, L, W, H):
        c, s = math.cos(yaw), math.sin(yaw)
        a = np.arange(-L / 2 + 0.3, L / 2 - 0.3 + 1e-6, self.cell)
        b = np.arange(-W / 2 + 0.2, W / 2 - 0.2 + 1e-6, self.cell)
        h = np.arange(z + 0.45, z + H - 0.15 + 1e-6, self.cell)
        A, B, Hh = np.meshgrid(a, b, h, indexing="ij")
        P = np.stack([x + c * A - s * B, y + s * A + c * B, Hh], -1).reshape(-1, 3)
        ijk = np.floor((P - self.lo) / self.cell).astype(np.int64)
        ok = (ijk >= 0).all(1) & (ijk < self.shape).all(1)
        ijk = ijk[ok]
        return float(self.g[ijk[:, 0], ijk[:, 1], ijk[:, 2]].sum()) / max(len(P), 1)


def stitch(tr, info, labels, drop, frames, path, T, max_gap=3.0):
    ts = np.array([f["t"] for f in frames])
    ego_yaw = np.array([math.atan2(t[1, 0], t[0, 0]) for t in T])
    frag = {}
    for i, ents in enumerate(tr["frames"]):
        for e in ents:
            if e[0] not in drop and not info[e[0]]["static"]:
                frag.setdefault(e[0], []).append((i, e[1], e[2], e[3]))
    frag = {k: np.array(v) for k, v in frag.items() if len(v) >= 2}

    def vel(a, at_end):
        sel = a[-20:] if at_end else a[:20]
        dt = ts[int(sel[-1, 0])] - ts[int(sel[0, 0])]
        return (sel[-1, 1:3] - sel[0, 1:3]) / dt if dt > 0 else np.zeros(2)

    def col(tid):
        return np.array(info[tid]["color"], float)

    def rel(i, xy):                               # position in our car's frame at frame i (x ahead, y left)
        R, t = T[i][:2, :2], T[i][:2, 3]
        return (np.asarray(xy) - t) @ R

    order = sorted(frag, key=lambda k: frag[k][0, 0])
    chains = []                                   # list of [tid, ...]
    n_dup = 0
    for tid in order:
        a = frag[tid]
        t0 = ts[int(a[0, 0])]
        best, best_d = None, None
        for ch in chains:
            b = np.concatenate([frag[k] for k in ch])
            t_end = ts[int(b[-1, 0])]
            gap = t0 - t_end
            if not (-0.5 <= gap <= max_gap) or np.linalg.norm(col(ch[0]) - col(tid)) > 90:
                continue
            pred = b[-1, 1:3] + vel(b, True) * max(gap, 0.0)
            d = float(np.linalg.norm(pred - a[0, 1:3]))
            ok = d < 2.5 + 1.5 * max(gap, 0.0)
            # a car driving along with us keeps its place relative to us: compare with where it was relative to us
            # over its last 3 s (the end of a fragment is often where the tracker slid onto something else)
            ra = rel(int(a[0, 0]), a[0, 1:3])
            tail = b[b[:, 0] >= b[-1, 0] - 60]
            dr = min(float(np.linalg.norm(rel(int(r[0]), r[1:3]) - ra)) for r in tail)
            if dr < 3.0:
                ok, d = True, min(d, dr)
            if ok and (best_d is None or d < best_d):
                best, best_d = ch, d
        if best is not None:
            best.append(tid)
            continue
        # a short fragment running beside a longer track of the same paint at the same time: a duplicate of that car
        dup = False
        for ch in chains:
            b = np.concatenate([frag[k] for k in ch])
            ov = [j for j in a[:, 0].astype(int) if b[0, 0] <= j <= b[-1, 0]]
            if len(ov) >= 0.7 * len(a) and len(a) < 0.5 * len(b) and np.linalg.norm(col(ch[0]) - col(tid)) < 60:
                bi = {int(r[0]): r for r in b}
                dd = [np.linalg.norm(bi[j][1:3] - a[a[:, 0] == j][0, 1:3]) for j in ov if j in bi]
                if dd and np.median(dd) < 10.0:
                    dup = True
                    break
        if dup:
            drop.add(tid)
            n_dup += 1
            continue
        chains.append([tid])
    n_join = 0
    for ch in chains:
        b = np.concatenate([frag[k] for k in ch])
        b = b[np.argsort(b[:, 0], kind="stable")]
        _, keep = np.unique(b[:, 0], return_index=True)
        b = b[keep]
        # samples that jump sideways relative to us (the tracker slid onto a parked car) are dropped
        rl = np.array([rel(int(r[0]), r[1:3]) for r in b])
        med = np.array([np.median(rl[max(0, k - 20):k + 21, 1]) for k in range(len(rl))])
        good = np.abs(rl[:, 1] - med) < 1.2
        # an excursion away from its usual place beside us that comes back (seconds on a parked row): drop it too;
        # a real lane change does not come back
        off = np.abs(rl[:, 1] - np.median(rl[:, 1])) > 1.0
        k = 0
        while k < len(off):
            if off[k]:
                e_ = k
                while e_ < len(off) and off[e_]:
                    e_ += 1
                if k > 0 and e_ < len(off):
                    good[k:e_] = False
                k = e_
            else:
                k += 1
        if good.sum() >= 2:
            b, rl = b[good], rl[good]
        # alongside us when first / last seen: it was there a little before / after too (held relative to us)
        ext = int(round(1.5 / max(np.median(np.diff(ts)), 1e-3)))
        pre, post = [], []
        if abs(rl[0, 0]) < 15 and abs(rl[0, 1]) < 4.5:
            for j in range(max(0, int(b[0, 0]) - ext), int(b[0, 0])):
                R, t = T[j][:2, :2], T[j][:2, 3]
                pre.append([j, *(R @ rl[0] + t), b[0, 3]])
        if abs(rl[-1, 0]) < 15 and abs(rl[-1, 1]) < 4.5:
            for j in range(int(b[-1, 0]) + 1, min(len(frames), int(b[-1, 0]) + 1 + ext)):
                R, t = T[j][:2, :2], T[j][:2, 3]
                post.append([j, *(R @ rl[-1] + t), b[-1, 3]])
        if pre or post:
            b = np.concatenate([np.array(pre).reshape(-1, 4), b, np.array(post).reshape(-1, 4)])
        idx = b[:, 0].astype(int)
        tt = ts[idx]
        i0, i1 = idx[0], idx[-1]
        full = np.arange(i0, i1 + 1)
        # gaps: Hermite curve between the last seen state and the next one (no straight-line pop, no stop)
        xs, ys = np.interp(ts[full], tt, b[:, 1]), np.interp(ts[full], tt, b[:, 2])
        for k in range(len(idx) - 1):
            if idx[k + 1] - idx[k] > 3:
                p0, p1 = b[k, 1:3], b[k + 1, 1:3]
                v0, v1 = vel(b[:k + 1], True), vel(b[k + 1:], False)
                T_ = tt[k + 1] - tt[k]
                for j in range(idx[k] + 1, idx[k + 1]):
                    u = (ts[j] - tt[k]) / T_
                    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
                    q = h00 * p0 + h10 * T_ * v0 + h01 * p1 + h11 * T_ * v1
                    xs[j - i0], ys[j - i0] = q
        w = 9                                       # smooth the whole path (~0.45 s window)
        ker = np.ones(w) / w
        pad = lambda v: np.concatenate([np.full(w // 2, v[0]), v, np.full(w // 2, v[-1])])
        xs, ys = np.convolve(pad(xs), ker, "valid"), np.convolve(pad(ys), ker, "valid")
        zs = np.interp(ts[full], tt, b[:, 3])
        yaw, out = None, []
        for j, f in enumerate(full):
            ja, jb = max(0, j - 6), min(len(full) - 1, j + 6)
            dx, dy = xs[jb] - xs[ja], ys[jb] - ys[ja]
            want = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.4 else yaw
            if want is None:
                want = ego_yaw[f]
            d_ego = (want - ego_yaw[f] + math.pi) % (2 * math.pi) - math.pi
            if abs(d_ego) < math.radians(25):        # running alongside: follow the lane
                want = ego_yaw[f]
            elif abs(abs(d_ego) - math.pi) < math.radians(25):
                want = ego_yaw[f] + math.pi           # oncoming lane
            if yaw is None:
                yaw = want
            else:
                dd = (want - yaw + math.pi) % (2 * math.pi) - math.pi
                lim = math.radians(35) * (ts[f] - ts[full[j - 1]])          # at most 35 deg/s
                yaw += max(-lim, min(lim, dd))
            out.append([ch[0], round(float(xs[j]), 3), round(float(ys[j]), 3), round(float(zs[j]), 3), round(yaw, 4)])
        for k in ch[1:]:
            drop.add(k)
            n_join += 1
        for i in range(len(tr["frames"])):
            tr["frames"][i] = [e for e in tr["frames"][i] if e[0] not in ch]
        for f, e in zip(full, out):
            tr["frames"][f].append(e)
    return n_join, n_dup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--kind", default="", choices=["", "av2", "nuscenes", "rig"])
    ap.add_argument("--src", default="")
    ap.add_argument("--scene", default="")
    ap.add_argument("--labels", nargs="*", default=[], help="visual-check label files (globs ok)")
    ap.add_argument("--every", type=int, default=4, help="frames between photo checks")
    ap.add_argument("--min-car", type=float, default=0.35, help="photo share a vehicle needs")
    ap.add_argument("--sure-car", type=float, default=0.6, help="photo share that keeps a car although it touches the map")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    b = a.bundle
    raw = os.path.join(b, "tracks_raw.json")
    cur = json.load(open(os.path.join(b, "tracks.json")))
    if not cur.get("verified") or not os.path.exists(raw):       # a fresh tracks.json from track_objects.py
        shutil.copyfile(os.path.join(b, "tracks.json"), raw)
    tr = json.load(open(raw))
    tr["verified"] = True
    tl = json.load(open(os.path.join(b, "timeline.json")))
    frames = tl["frames"]
    info = {t["id"]: t for t in tr["tracks"]}
    types = tr["types"]

    def dims(tid):
        t = info[tid]
        L, W, H = types[t["type"]]
        return L * t["scale"] * t["stretch"], W * t["scale"], H * t["scale"]

    car = tl.get("car") or {}
    eL, eW, ero = car.get("length", 4.65), car.get("width", 1.9), car.get("rear_overhang", 1.0)
    T = [np.array(f["T_we"]) for f in frames]
    path = np.array([t[:2, 3] for t in T])
    pose_of = {}
    for i, ents in enumerate(tr["frames"]):
        for e in ents:
            pose_of.setdefault(e[0], []).append((i, e))
    drop, why, score = set(), {}, {}

    def on_path(e, tid):
        L, W, _ = dims(tid)
        c, s = math.cos(e[4]), math.sin(e[4])
        d = path - np.array(e[1:3])
        return bool(((np.abs(d @ np.array([c, s])) < L / 2 + 0.5) & (np.abs(d @ np.array([-s, c])) < W / 2 + eW / 2 - 0.3)).any())

    # ---- 1. our own path (moving: per frame)
    for i, ents in enumerate(tr["frames"]):
        keep = []
        for e in ents:
            if not info[e[0]]["static"]:
                p = (np.array([e[1], e[2], T[i][2, 3]]) - T[i][:3, 3]) @ T[i][:3, :3]
                L, W, _ = dims(e[0])
                if -ero - L / 2 < p[0] < eL - ero + L / 2 and abs(p[1]) < (eW + W) / 2 - 0.2:
                    continue
            keep.append(e)
        tr["frames"][i] = keep

    # ---- 2. the photos: vehicle masks, parked cars moved onto the vehicle pixels, photo score
    moved = 0
    if a.src:
        import torch
        import torch.nn.functional as F
        from transformers import SegformerForSemanticSegmentation
        from rv.geom import inv_T
        from rv.sources import load_av2, load_nuscenes, load_rig
        sc = {"av2": lambda: load_av2(a.src), "nuscenes": lambda: load_nuscenes(a.src, a.scene),
              "rig": lambda: load_rig(a.src)}[a.kind]()
        dev = torch.device("cuda")
        m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b3-finetuned-ade-512-512").to(dev).half().eval()
        lab = {v.split(";")[0].strip(): int(k) for k, v in m.config.id2label.items()}
        veh = torch.tensor([lab[n] for n in ("car", "bus", "truck", "van") if n in lab], device=dev)
        # a bicycle / motorcycle track: the bike and its rider (ADE20k 'minibike' is a motorbike)
        two = torch.tensor([lab[n] for n in ("bicycle", "minibike", "person") if n in lab], device=dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1).half()
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1).half()
        cache = {}
        n_frames = min(len(sc.master), len(frames))

        def view(i, cam):
            if (i, cam) not in cache:
                cf = sc.frames[cam][sc.master[i][1][cam]]
                im = cv2.imread(cf.path)[..., ::-1]
                h0, w0 = im.shape[:2]
                s_ = 640 / max(h0, w0)
                x = torch.from_numpy(np.ascontiguousarray(cv2.resize(im, (int(w0 * s_) // 32 * 32, int(h0 * s_) // 32 * 32))))
                x = x.to(dev).permute(2, 0, 1)[None].half() / 255
                with torch.no_grad():
                    sm = m(pixel_values=(x - mean) / std).logits.float().softmax(1)
                    p = torch.cat([sm[:, veh].sum(1), sm[:, two].sum(1)])
                vm, vt = F.interpolate(p[None], size=(h0 // 4, w0 // 4), mode="bilinear")[0].cpu().numpy() > 0.5
                K4 = cf.K.copy()
                K4[:2] /= 4
                cache[(i, cam)] = (vm, vt, K4, inv_T(cf.T_world_ego @ cf.T_ego_cam))
            return cache[(i, cam)]

        def coverage(views, x, y, z, yaw, L, W, H, two_wheeler=False):
            vals = []
            C = box_corners(x, y, z, yaw, L, W, H)
            for vmv, vmt, K4, Tcw in views:
                vm = vmt if two_wheeler else vmv
                pc = C @ Tcw[:3, :3].T + Tcw[:3, 3]
                if (pc[:, 2] < 0.5).any():
                    continue
                uv = (pc @ K4.T)[:, :2] / pc[:, 2:3]
                mask = np.zeros(vm.shape, np.uint8)
                cv2.fillConvexPoly(mask, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
                if mask.sum() >= 40:
                    vals.append(float(vm[mask > 0].mean()))
            return vals

        for tid, lst in pose_of.items():
            L, W, H = dims(tid)
            if info[tid]["static"]:
                e = lst[0][1]
                near = [i for i in range(0, n_frames, a.every) if 5 < np.linalg.norm(path[i] - np.array(e[1:3])) < 28]
                views = []
                for i in near:
                    for cam in sc.cams:
                        cf = sc.frames[cam][sc.master[i][1][cam]]
                        Tcw = inv_T(cf.T_world_ego @ cf.T_ego_cam)
                        pc = box_corners(e[1], e[2], e[3], e[4], L, W, H) @ Tcw[:3, :3].T + Tcw[:3, 3]
                        if (pc[:, 2] > 0.5).all():
                            uvm = ((pc @ cf.K.T)[:, :2] / pc[:, 2:3]).mean(0)
                            if 0 < uvm[0] < 2 * cf.K[0, 2] and 0 < uvm[1] < 2 * cf.K[1, 2]:
                                views.append(view(i, cam))
                if not views:
                    continue
                c, s = math.cos(e[4]), math.sin(e[4])
                base = coverage(views, e[1], e[2], e[3], e[4], L, W, H)
                base_v = float(np.mean(base)) if base else 0.0
                best, best_v = (0.0, 0.0), base_v
                for da in np.arange(-2.0, 2.01, 0.25):
                    for dc in np.arange(-2.0, 2.01, 0.25):
                        v = coverage(views, e[1] + c * da - s * dc, e[2] + s * da + c * dc, e[3], e[4], L, W, H)
                        mv = float(np.mean(v)) if v else 0.0
                        if mv > best_v + 1e-6:
                            best, best_v = (da, dc), mv
                if best_v > base_v + 0.08 and best != (0.0, 0.0):
                    da, dc = best
                    nx, ny = e[1] + c * da - s * dc, e[2] + s * da + c * dc
                    for _, ee in lst:
                        ee[1], ee[2] = round(nx, 3), round(ny, 3)
                    moved += 1
                e = lst[0][1]
                score[tid] = coverage(views, e[1], e[2], e[3], e[4], L, W, H)
            else:
                vals = []
                for i, e in lst:
                    if i % a.every or i >= n_frames:
                        continue
                    for cam in sc.cams:
                        vals += coverage([view(i, cam)], e[1], e[2], e[3], e[4], L, W, H,
                                         two_wheeler=info[tid]["type"] in ("bicycle", "motorcycle"))
                score[tid] = vals

    # ---- 3. path (parked) and map
    orig = os.path.dirname(os.path.realpath(os.path.join(b, "objects")))
    occ = Occupancy(np.load(os.path.join(orig, "static.npz"))["xyz"])
    inside = {}
    for tid, lst in pose_of.items():
        L, W, H = dims(tid)
        if info[tid]["static"]:
            e = lst[0][1]
            if on_path(e, tid):
                # a parked car's box pushed into our lane (partial views): slide it sideways off our path, to the
                # nearest spot that is also free of map points; only if there is none is it dropped
                c, s = math.cos(e[4]), math.sin(e[4])
                for off in sorted(np.arange(-2.6, 2.61, 0.2), key=abs):
                    x, y = e[1] - s * off, e[2] + c * off
                    if not on_path([0, x, y, e[3], e[4]], tid) and occ.share(x, y, e[3], e[4], L, W, H) <= 0.05:
                        for _, ee in lst:
                            ee[1], ee[2] = round(x, 3), round(y, 3)
                        moved += 1
                        break
                else:
                    drop.add(tid)
                    why[tid] = "on our path"
                    continue
                e = lst[0][1]
            share = occ.share(e[1], e[2], e[3], e[4], L, W, H)
            if share > 0.03:                                       # try a small slide sideways out of the wall
                c, s = math.cos(e[4]), math.sin(e[4])
                for off in sorted(np.arange(-1.2, 1.21, 0.2), key=abs):
                    x, y = e[1] - s * off, e[2] + c * off
                    if occ.share(x, y, e[3], e[4], L, W, H) <= 0.03 and not on_path([0, x, y, e[3], e[4]], tid):
                        for _, ee in lst:
                            ee[1], ee[2] = round(x, 3), round(y, 3)
                        share = 0.0
                        moved += 1
                        break
            if share > 0.03:
                inside[tid] = share
        else:
            sh = float(np.median([occ.share(e[1], e[2], e[3], e[4], L, W, H) for _, e in lst[::5]]))
            if sh > 0.06:
                inside[tid] = sh

    # ---- 4. decide
    labels = {}
    for pat in a.labels:                                        # later files win (a second check overrides the first)
        for f in sorted(glob.glob(pat)):
            for it in json.load(open(f)):
                labels[int(it["id"])] = it
    n_relabel = 0
    for tid in pose_of:
        if tid in drop:
            continue
        sc_ = score.get(tid, [])
        ph = float(np.median(sc_)) if sc_ else None
        lb = labels.get(tid)
        conf = float(lb.get("confidence", 1)) if lb else 0.0
        if lb is not None and lb.get("vehicle"):                  # type and paint from the visual check
            t = info[tid]
            if lb.get("type") in types and lb["type"] != t["type"]:
                t["type"] = lb["type"]
                n_relabel += 1
            t["stretch"], t["scale"] = 1.0, float(np.clip(t["scale"], 0.92, 1.08))
            if isinstance(lb.get("color"), str) and lb["color"].startswith("#") and len(lb["color"]) == 7:
                t["color"] = [int(lb["color"][k:k + 2], 16) for k in (1, 3, 5)]
        if lb is not None and lb.get("fit") == "bad":
            drop.add(tid)                                          # a real car, but our box is mostly off it
            why[tid] = "visual check: misplaced"
            continue
        if lb is not None and conf >= 0.4:
            if not lb.get("vehicle"):
                drop.add(tid)
                why[tid] = "visual check: not a vehicle"
            continue                                               # the visual check vouches for it
        e0 = pose_of[tid][0][1]
        g = frames[int(np.argmin(np.linalg.norm(path - np.array(e0[1:3]), axis=1)))]["ground"]
        if info[tid]["static"] and e0[3] > g + 0.5:
            drop.add(tid)                                          # floats at shop-window height
            why[tid] = "raised off the ground"
            continue
        if tid in inside and (ph is None or ph < a.sure_car):
            drop.add(tid)
            why[tid] = "inside the map"
        elif a.src and info[tid]["static"] and ph is None:
            drop.add(tid)
            why[tid] = "never seen in a photo"
        elif ph is not None and ph < a.min_car and len(sc_) >= 2:
            drop.add(tid)
            why[tid] = "photos show no vehicle"
    if a.report:
        for tid in sorted(pose_of):
            sc_ = score.get(tid, [])
            print(f"  id {tid:3d} {'parked' if info[tid]['static'] else 'moving'} {info[tid]['type']:9s} map "
                  f"{inside.get(tid, 0):.2f} photo {np.median(sc_) if sc_ else -1:.2f} views {len(sc_)} "
                  f"label {labels.get(tid, {}).get('vehicle', '-')}{' DROP ' + why[tid] if tid in why else ''}")
    # ---- 5. one moving vehicle = one continuous track: fragments of the same car (it leaves the cameras' view now and
    # then) are joined across gaps up to 3 s (constant-velocity prediction, same paint), the gaps filled with a smooth
    # curve, short duplicates running beside a longer track of the same car dropped, and the heading taken from the
    # smoothed path, rate-limited and aligned with the lanes (our own heading) when the car runs alongside.
    n_join, n_dup = stitch(tr, info, labels, drop, frames, path, T)
    print(f"  {n_join} fragments joined into continuous tracks, {n_dup} duplicate fragments dropped")

    # wheels on the road: kept vehicles sit on the ground of the nearest pose
    for tid, lst in pose_of.items():
        if tid not in drop:
            for i, e in lst:
                e[3] = round(float(frames[int(np.argmin(np.linalg.norm(path - np.array(e[1:3]), axis=1)))]["ground"]), 3)

    # parked cars lined up the way they stand: along the street, in rows, not overlapping (tools/align_parked.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from align_parked import align
    for i in range(len(tr["frames"])):
        tr["frames"][i] = [e for e in tr["frames"][i] if e[0] not in drop]
    r = align(tr, frames, b)
    print(f"  parked cars: {r['turned']} turned to the street, {r['across']} moved onto their row, {r['along']} slid "
          f"along it, {r.get('parked_dropped', 0)} duplicates dropped; {r['moving_dropped']} moving-vehicle placements on a parked car dropped")
    if os.path.exists(os.path.join(b, "tracks_unaligned.json")):
        os.remove(os.path.join(b, "tracks_unaligned.json"))              # stale input of a standalone align run

    # one vehicle per place again (types and sizes changed): vouched-for first, then parked, then longer tracks
    def prio(e):
        lb = labels.get(e[0])
        return (-(float(lb.get("confidence", 0)) if lb and lb.get("vehicle") else 0.0), not info[e[0]]["static"],
                -info[e[0]].get("seen", 0))
    n_overlap = 0
    for i in range(len(tr["frames"])):
        kept = []
        for e in sorted((e for e in tr["frames"][i] if e[0] not in drop), key=prio):
            Le, We, _ = dims(e[0])
            clash = False
            for k in kept:
                Lk, Wk, _ = dims(k[0])
                c, s_ = math.cos(k[4]), math.sin(k[4])
                dx, dy = e[1] - k[1], e[2] - k[2]
                if abs(c * dx + s_ * dy) < 0.75 * (Lk + Le) / 2 and abs(-s_ * dx + c * dy) < 0.75 * (Wk + We) / 2:
                    clash = True
                    break
            if clash:
                n_overlap += 1
            else:
                kept.append(e)
        tr["frames"][i] = kept
    print(f"  {n_overlap} overlapping placements removed after relabelling")
    json.dump(tr, open(os.path.join(b, "tracks.json"), "w"))
    reasons = {}
    for v in why.values():
        reasons[v] = reasons.get(v, 0) + 1
    print(f"{os.path.basename(os.path.normpath(b))}: {len(pose_of)} vehicles, kept {len(pose_of) - len(drop)}, dropped "
          f"{reasons}, {moved} parked cars moved onto their vehicle, {len(labels)} labels ({n_relabel} retyped)")


if __name__ == "__main__":
    main()
