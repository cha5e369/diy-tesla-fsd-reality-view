"""The structured scene: the semantic voxel map around the car (rv/live/voxelmap.py) turned into the things a street
is made of, rebuilt a few times a second while the map grows and changes, with stable identities.

  ground     the street surface on a 2D grid of `cell` m: road, lane markings, sidewalks, terrain, with its height;
             small holes closed from their neighbours. Sent as tiles of 32 x 32 cells, only those that changed.
  buildings  building fronts as straight segments (Hough lines on the cells that hold building voxels, merged when
             collinear), each with its height above the ground and its colour; segments of one connected block of
             cells form one building.
  walls, fences  the same, from wall and fence voxels.
  poles, traffic signs, traffic lights   clusters of pole / sign / light cells: a cluster with enough light (sign)
             votes is a traffic light (sign) on its pole, otherwise a pole; height, head height, which way it faces.
  trees, bushes  clusters of vegetation: tall and compact = a tree (crowns that touch are split at their tops), low =
             a bush or hedge.

Everything is measured in the map (world) frame. Identities: each new detection is matched to what was there before
(points by distance within a gate, segments by direction, offset and overlap), positions are smoothed, a thing is
shown after it was found twice and dropped after it was missed three times in a row (or left the radius), so the
scene stays coherent while it is updated continuously. Vehicles and people are not here: they never enter the static
map; the tracker (rv/live/tracker.py) draws them.
"""
import math
import struct
import threading
import time

import cv2
import numpy as np
import torch

from .semantics import SEM

TILE = 32                                       # cells per ground tile side
MSG_GROUND, MSG_GROUND_REMOVE = 5, 6
# the scene's groups are the semantic classes 1..11 (road .. vegetation), index = class - 1
G_ROAD, G_MARK, G_SIDE, G_TERR, G_BLD, G_WALL, G_FENCE, G_POLE, G_LIGHT, G_SIGN, G_VEG = range(11)
NG = 11
GROUND_CLASSES = (SEM["road"], SEM["lane_marking"], SEM["sidewalk"], SEM["terrain"])
SEG_KINDS = ("building", "wall", "fence")
FAMILY = {"pole": "post", "traffic_sign": "post", "traffic_light": "post", "tree": "veg", "bush": "veg",
          "building": "building", "wall": "wall", "fence": "fence"}
GATE = {"post": 1.2, "veg": 2.2}


def pack_tile(tx, ty, cell, cls, zcm):
    """Ground tile: u8 type, u8 0, u16 cells per side, i32 tile x, y (tile = cells per side x cell metres), f32 cell
    size; then cells^2 u8 classes (SEM codes, 0 = nothing) and cells^2 i16 heights (cm), row-major from (x0, y0)."""
    return struct.pack("<BBHiif", MSG_GROUND, 0, TILE, tx, ty, cell) + cls.astype(np.uint8).tobytes() + \
        zcm.astype("<i2").tobytes()


def pack_tile_remove(tx, ty):
    return struct.pack("<BBHii", MSG_GROUND_REMOVE, 0, 0, tx, ty)


def _box(img, k):
    return cv2.boxFilter(img.astype(np.float32), -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)


# ------------------------------------------------------------------------------------------------- segments
def _dir(s):
    d = s[2:] - s[:2]
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else np.array([1.0, 0.0]), n


def _mergeable(a, b, ang_tol, dist_tol, gap_tol):
    da, la = _dir(a)
    db, lb = _dir(b)
    if abs(float(da @ db)) < math.cos(ang_tol):
        return False
    nrm = np.array([-da[1], da[0]])
    if max(abs(float((b[:2] - a[:2]) @ nrm)), abs(float((b[2:] - a[:2]) @ nrm))) > dist_tol:
        return False
    t0, t1 = sorted((float((b[:2] - a[:2]) @ da), float((b[2:] - a[:2]) @ da)))
    gap = max(t0 - la, -t1, 0.0)
    return gap <= gap_tol


def _merge(a, b):
    da, la = _dir(a)
    db, lb = _dir(b)
    if float(da @ db) < 0:
        db = -db
    d = da * la + db * lb
    d /= max(np.linalg.norm(d), 1e-9)
    pts = np.stack([a[:2], a[2:], b[:2], b[2:]])
    w = np.array([la, la, lb, lb]) + 1e-6
    c = (pts * w[:, None]).sum(0) / w.sum()
    t = (pts - c) @ d
    return np.concatenate([c + d * t.min(), c + d * t.max()])


def merge_segments(segs, ang_tol=math.radians(12), dist_tol=1.5, gap_tol=3.0):
    """Collinear, overlapping or nearly touching segments (in cells) -> one each, until nothing merges."""
    segs = [np.asarray(s, np.float64) for s in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        out, used = [], [False] * len(segs)
        for i in range(len(segs)):
            if used[i]:
                continue
            a = segs[i]
            for j in range(i + 1, len(segs)):
                if not used[j] and _mergeable(a, segs[j], ang_tol, dist_tol, gap_tol):
                    a = _merge(a, segs[j])
                    used[j] = changed = True
            out.append(a)
        segs = out
    return segs


def extend_segment(seg, mask, max_gap):
    """Grows a segment (cells) along its own direction while `mask` has cells within one cell of the line, across
    gaps of up to max_gap cells: the probabilistic Hough transform leaves pieces of a long front unassigned."""
    d, _ = _dir(seg)
    nrm = np.array([-d[1], d[0]])
    H, W = mask.shape

    def walk(p, sgn):
        last, q, gap = p.copy(), p.copy(), 0.0
        while gap <= max_gap:
            q = q + sgn * d * 0.5
            if not (0 <= q[0] < W and 0 <= q[1] < H):
                break
            hit = False
            for o in (-1.0, 0.0, 1.0):
                x, y = int(round(q[0] + nrm[0] * o)), int(round(q[1] + nrm[1] * o))
                if 0 <= x < W and 0 <= y < H and mask[y, x]:
                    hit = True
                    break
            if hit:
                last, gap = q.copy(), 0.0
            else:
                gap += 0.5
        return last
    return np.concatenate([walk(np.asarray(seg[:2], np.float64), -1.0), walk(np.asarray(seg[2:], np.float64), 1.0)])


# ------------------------------------------------------------------------------------------------- identities
class EntityTracker:
    """Stable ids for the scene's things across rebuilds (see the module docstring)."""

    def __init__(self, min_hits=2, max_miss=3, alpha=0.5):
        self.min_hits, self.max_miss, self.alpha = min_hits, max_miss, alpha
        self.items = {}
        self.next_id = 1

    def reset(self):
        self.items = {}

    @staticmethod
    def _seg_cost(old, d):
        a = np.array([old["x0"], old["y0"], old["x1"], old["y1"]])
        b = np.array([d["x0"], d["y0"], d["x1"], d["y1"]])
        da, la = _dir(a)
        db, _ = _dir(b)
        if abs(float(da @ db)) < math.cos(math.radians(16)):
            return None
        nrm = np.array([-da[1], da[0]])
        mid = (b[:2] + b[2:]) / 2
        off = abs(float((mid - a[:2]) @ nrm))
        if off > 1.6:
            return None
        t0, t1 = sorted((float((b[:2] - a[:2]) @ da), float((b[2:] - a[:2]) @ da)))
        gap = max(t0 - la, -t1, 0.0)
        if gap > 2.5:
            return None
        return off + 0.2 * gap

    def update(self, dets, ego_xy, radius):
        """dets: dicts with "kind" and either x, y (points) or x0, y0, x1, y1 (segments). -> the things to show."""
        pairs = []
        for iid, it in self.items.items():
            fam = FAMILY[it["kind"]]
            for j, d in enumerate(dets):
                if FAMILY[d["kind"]] != fam:
                    continue
                if fam in GATE:
                    dist = math.hypot(d["x"] - it["x"], d["y"] - it["y"])
                    if dist < GATE[fam]:
                        pairs.append((dist, iid, j))
                else:
                    c = self._seg_cost(it, d)
                    if c is not None:
                        pairs.append((c, iid, j))
        used_i, used_d, born = set(), set(), set()
        for _, iid, j in sorted(pairs, key=lambda p: p[0]):
            if iid in used_i or j in used_d:
                continue
            used_i.add(iid)
            used_d.add(j)
            self._update(self.items[iid], dets[j])
        for j, d in enumerate(dets):
            if j not in used_d:
                it = dict(d)
                it.update(id=self.next_id, hits=1, miss=0, votes={d["kind"]: 1.0})
                self.items[self.next_id] = it
                born.add(self.next_id)
                self.next_id += 1
        ex, ey = float(ego_xy[0]), float(ego_xy[1])
        for iid in list(self.items):
            it = self.items[iid]
            cx, cy = (it["x"], it["y"]) if "x" in it else ((it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2)
            if math.hypot(cx - ex, cy - ey) > radius + 3.0:              # left the map's radius
                del self.items[iid]
                continue
            if iid in used_i or iid in born:
                continue
            it["miss"] += 1
            it["comp"] = None                                            # not in this round's blocks
            if it["miss"] > self.max_miss:
                del self.items[iid]
        return [self._export(it) for it in self.items.values() if it["hits"] >= self.min_hits]

    def _update(self, it, d):
        a = self.alpha
        if "x" in d:
            it["x"] += a * (d["x"] - it["x"])
            it["y"] += a * (d["y"] - it["y"])
        else:
            if math.hypot(d["x0"] - it["x0"], d["y0"] - it["y0"]) > math.hypot(d["x0"] - it["x1"], d["y0"] - it["y1"]):
                d = dict(d, x0=d["x1"], y0=d["y1"], x1=d["x0"], y1=d["y0"])          # same orientation as before
            moved = max(math.hypot(d["x0"] - it["x0"], d["y0"] - it["y0"]), math.hypot(d["x1"] - it["x1"], d["y1"] - it["y1"]))
            k = a if moved < 0.6 else 1.0                 # a front that grew as the car drove by: take it whole
            for key in ("x0", "y0", "x1", "y1"):
                it[key] += k * (d[key] - it[key])
        for key in ("z", "h", "head", "r", "L", "W"):
            if key in d and key in it:
                it[key] += a * (d[key] - it[key])
        for key in ("yaw", "color", "comp"):
            if key in d:
                it[key] = d[key]
        for k in list(it["votes"]):
            it["votes"][k] *= 0.8
        it["votes"][d["kind"]] = it["votes"].get(d["kind"], 0.0) + 1.0
        it["kind"] = max(it["votes"], key=it["votes"].get)
        for key in ("L", "W", "r", "head"):
            if key in d and key not in it:
                it[key] = d[key]
        it["hits"] += 1
        it["miss"] = 0

    @staticmethod
    def _export(it):
        out = {"id": int(it["id"]), "kind": it["kind"]}
        for k in ("x", "y", "x0", "y0", "x1", "y1", "z", "h", "head", "r", "L", "W", "yaw"):
            if k in it and it[k] is not None:
                out[k] = round(float(it[k]), 3 if k in ("yaw",) else 2)
        if it.get("color") is not None:
            out["color"] = [int(v) for v in it["color"]]
        if it.get("bid") is not None:
            out["bid"] = int(it["bid"])
        return out


# ------------------------------------------------------------------------------------------------- the builder
class SceneBuilder:
    """Rebuilds the scene from the map (call build() from its own thread every `every` seconds)."""

    def __init__(self, vmap, cell=0.25, radius=50.0, min_seg=1.5, sem_min=0.6):
        """sem_min: the class support a voxel needs to count here (voxelmap.py; 0.6 ~ one clear sighting): voxels
        whose frames disagree about their class do not make things up."""
        self.vmap, self.cell, self.radius, self.min_seg, self.sem_min = vmap, float(cell), float(radius), min_seg, sem_min
        self.tiles = {}                         # (tx, ty) -> {"ver", "cls", "z", "payload", "empty"}
        self.removed = {}                       # tiles dropped recently -> when (clients are told for a while)
        self.tile_ver = 0                       # one counter for all tiles: a tile dropped and made again never
                                                # comes back with a version a client already holds
        self.ents = EntityTracker()
        self.lock = threading.Lock()
        self.scene = None
        self.seq = 0
        self.stats = {"ms": 0.0}
        self.road_ref = None                    # the street's road height (x0, y0, cell, grid): GroundAnchor

    def reset(self):
        with self.lock:
            now = time.monotonic()
            for k in self.tiles:
                self.removed[k] = now
            self.tiles = {}
            self.ents.reset()
            self.scene = None
            self.road_ref = None

    # ---- grids
    @torch.inference_mode()
    def _grids(self, r, ox, oy, G):
        """Voxels -> dense per-class grids: count, z max / min / sum, colour sum (numpy, (NG, G, G[, 3]))."""
        c = self.cell
        g = r["sem"].long() - 1
        keep = (g >= 0) & (g < NG)
        xyz, rgb, g = r["xyz"][keep], r["rgb"][keep], g[keep]
        ix = torch.floor((xyz[:, 0] - ox) / c).long()
        iy = torch.floor((xyz[:, 1] - oy) / c).long()
        ins = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        xyz, rgb, g, ix, iy = xyz[ins], rgb[ins], g[ins], ix[ins], iy[ins]
        cnt = np.zeros((NG, G, G), np.float32)
        zmax = np.full((NG, G, G), -np.inf, np.float32)
        zmin = np.full((NG, G, G), np.inf, np.float32)
        zsum = np.zeros((NG, G, G), np.float32)
        csum = np.zeros((NG, G, G, 3), np.float32)
        if g.numel() == 0:
            return cnt, zmax, zmin, zsum, csum
        key = (iy * G + ix) * NG + g
        uq, inv = torch.unique(key, return_inverse=True)
        U = uq.numel()
        z = xyz[:, 2]
        n = torch.zeros(U, device=z.device).index_add_(0, inv, torch.ones_like(z))
        zs = torch.zeros(U, device=z.device).index_add_(0, inv, z)
        zx = torch.full((U,), -1e9, device=z.device).scatter_reduce_(0, inv, z, "amax", include_self=True)
        zn = torch.full((U,), 1e9, device=z.device).scatter_reduce_(0, inv, z, "amin", include_self=True)
        cs = torch.zeros(U, 3, device=z.device).index_add_(0, inv, rgb.float())
        uq = uq.cpu().numpy()
        gg, cell_i = uq % NG, uq // NG
        yy, xx = cell_i // G, cell_i % G
        cnt[gg, yy, xx] = n.cpu().numpy()
        zmax[gg, yy, xx] = zx.cpu().numpy()
        zmin[gg, yy, xx] = zn.cpu().numpy()
        zsum[gg, yy, xx] = zs.cpu().numpy()
        csum[gg, yy, xx] = cs.cpu().numpy()
        return cnt, zmax, zmin, zsum, csum

    def _ground(self, cnt, zsum, ego_z):
        """-> ground classes (G, G) uint8 SEM codes, ground height (G, G) float (nan where none), filled height."""
        gs = cnt[G_ROAD] + cnt[G_MARK] + cnt[G_SIDE] + cnt[G_TERR]
        has = gs > 0
        surf = np.stack([cnt[G_ROAD] + cnt[G_MARK], cnt[G_SIDE], cnt[G_TERR]])
        base = np.array([SEM["road"], SEM["sidewalk"], SEM["terrain"]], np.uint8)[np.argmax(surf, 0)]
        cls = np.where(has, base, 0).astype(np.uint8)
        z = np.where(has, (zsum[G_ROAD] + zsum[G_MARK] + zsum[G_SIDE] + zsum[G_TERR]) / np.maximum(gs, 1), np.nan)
        blocked = (cnt[G_BLD] + cnt[G_WALL] + cnt[G_FENCE]) > 0
        # close holes up to two cells wide (far ground is sampled sparsely): a cell the closing adds takes the class
        # most common around it and the mean height there; never under a building, wall or fence
        valid = (cls > 0).astype(np.uint8)
        closed = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        fill = closed & (valid == 0) & ~blocked
        if fill.any():
            votes = np.stack([_box((cls == k).astype(np.float32), 5) for k in base_set()])
            vf = valid.astype(np.float32)
            zf = _box(np.nan_to_num(z) * vf, 5) / np.maximum(_box(vf, 5), 1e-6)
            cls = np.where(fill, np.array(base_set(), np.uint8)[np.argmax(votes, 0)], cls)
            z = np.where(fill, zf, z)
        # speckles: a lone cell of another surface inside a uniform one takes its neighbours' class
        for k in (SEM["road"], SEM["sidewalk"], SEM["terrain"]):
            same = _box((cls == k).astype(np.float32), 3)
            flip = (cls > 0) & (cls != k) & (cls != SEM["lane_marking"]) & (same >= 7)
            cls = np.where(flip, k, cls)
        mark = (cnt[G_MARK] >= np.maximum(1.0, 0.2 * gs)) & (cls == SEM["road"])     # paint covers part of a cell
        cls = np.where(mark, SEM["lane_marking"], cls).astype(np.uint8)
        valid = np.isfinite(z)
        zfill = np.where(valid, z, np.nan)
        for k in (9, 41):
            num, den = _box(np.where(valid, z, 0.0), k), _box(valid.astype(np.float32), k)
            zfill = np.where(np.isfinite(zfill), zfill, np.where(den > 0, num / np.maximum(den, 1e-6), np.nan))
        zfill = np.where(np.isfinite(zfill), zfill, ego_z)
        return cls, z, zfill

    # ---- build
    def build(self, ego_xy, ego_z, t):
        t0 = time.perf_counter()
        c, R = self.cell, self.radius
        TM = TILE * c
        ox = math.floor((ego_xy[0] - R) / TM) * TM
        oy = math.floor((ego_xy[1] - R) / TM) * TM
        nt = int(math.ceil((2 * R + TM) / TM))
        G = nt * TILE
        r = self.vmap.region(ego_xy, R, sem_min=self.sem_min)
        cnt, zmax, zmin, zsum, csum = self._grids(r, ox, oy, G)
        cls, zg, zfill = self._ground(cnt, zsum, ego_z)
        road = (cls == SEM["road"]) | (cls == SEM["lane_marking"])
        self.road_ref = (ox, oy, c, np.where(road & np.isfinite(zg), zg, np.nan).astype(np.float32))
        def world(ix, iy):                                   # cell centres
            return ox + (np.asarray(ix) + 0.5) * c, oy + (np.asarray(iy) + 0.5) * c

        dets = []
        comp_bld = None
        for kind, gi, min_h in (("building", G_BLD, 1.5), ("wall", G_WALL, 0.4), ("fence", G_FENCE, 0.4)):
            mask = (cnt[gi] > 0).astype(np.uint8)
            if mask.sum() < 4:
                continue
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if kind == "building":
                _, comp_bld = cv2.connectedComponents(cv2.dilate(closed, np.ones((3, 3), np.uint8)), connectivity=8)
            minlen = max(3, int(round(self.min_seg / c)))
            lines = cv2.HoughLinesP(closed * 255, 1, np.pi / 180, threshold=max(4, minlen // 2),
                                    minLineLength=minlen, maxLineGap=max(2, int(round(1.2 / c))))
            if lines is None:
                continue
            gap = max(3.0, 1.5 / c)
            segs = merge_segments([l.astype(np.float64) for l in np.asarray(lines).reshape(-1, 4)],
                                  dist_tol=max(1.5, 0.6 / c), gap_tol=gap)
            segs = merge_segments([extend_segment(sg, closed, gap) for sg in segs], dist_tol=max(1.5, 0.6 / c),
                                  gap_tol=gap)
            zx = cv2.dilate(np.where(np.isfinite(zmax[gi]), zmax[gi], -1e9).astype(np.float32), np.ones((3, 3), np.uint8))
            ccnt = _box(cnt[gi], 3)
            ccol = np.stack([_box(csum[gi, ..., k], 3) for k in range(3)], -1)
            for s in segs:
                L = math.hypot(s[2] - s[0], s[3] - s[1]) * c
                if L < self.min_seg:
                    continue
                n = max(2, int(L / (0.5 * c)))
                px = np.clip(np.round(np.linspace(s[0], s[2], n)).astype(int), 0, G - 1)
                py = np.clip(np.round(np.linspace(s[1], s[3], n)).astype(int), 0, G - 1)
                top = zx[py, px]
                top = top[top > -1e8]
                if len(top) < 2:
                    continue
                gz = float(np.median(zfill[py, px]))
                h = float(np.percentile(top, 90)) - gz
                if h < min_h:
                    continue
                w = ccnt[py, px].sum()
                col = (ccol[py, px].sum(0) / max(w, 1e-6)).clip(0, 255) if w > 0 else None
                x0, y0 = world(s[0], s[1])
                x1, y1 = world(s[2], s[3])
                d = {"kind": kind, "x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1), "z": gz,
                     "h": h, "color": None if col is None else col.round().astype(int).tolist()}
                if kind == "building" and comp_bld is not None:
                    lab = comp_bld[py, px]
                    lab = lab[lab > 0]
                    d["comp"] = int(np.bincount(lab).argmax()) if len(lab) else 0
                dets.append(d)
        dets += self._posts(cnt, zmax, zmin, zsum, csum, zfill, cls, world, ego_xy)
        dets += self._vegetation(cnt, zmax, zmin, csum, zfill, world)
        items = self.ents.update(dets, ego_xy, R)
        # buildings: the fronts found in one connected block of building cells share the smallest id among them
        # (kept when a front is not in this round's blocks, so the grouping does not flicker)
        groups = {}
        for it in self.ents.items.values():
            if it["kind"] == "building" and it.get("comp"):
                groups.setdefault(it["comp"], []).append(it["id"])
        for it in items:
            if it["kind"] == "building":
                full = self.ents.items[it["id"]]
                ids = groups.get(full.get("comp"))
                if ids:
                    full["bid"] = min(ids + [full.get("bid", ids[0])]) if full.get("bid") in ids else min(ids)
                it["bid"] = int(full.get("bid") or it["id"])
        counts = {}
        for it in items:
            counts[it["kind"]] = counts.get(it["kind"], 0) + 1
        counts["building"] = len({it["bid"] for it in items if it["kind"] == "building"})
        counts["building_fronts"] = sum(1 for it in items if it["kind"] == "building")
        area = c * c
        counts["road_m2"] = int(np.sum((cls == SEM["road"]) | (cls == SEM["lane_marking"])) * area)
        counts["sidewalk_m2"] = int(np.sum(cls == SEM["sidewalk"]) * area)
        counts["terrain_m2"] = int(np.sum(cls == SEM["terrain"]) * area)
        counts["marking_m"] = int(np.sum(cls == SEM["lane_marking"]) * c)
        self._tiles(cls, zg, zfill, ox, oy, nt, ego_xy)
        self.seq += 1
        ms = (time.perf_counter() - t0) * 1e3
        self.stats["ms"] = ms
        scene = {"type": "scene", "seq": self.seq, "t": round(float(t), 3), "cell": c, "radius": R, "tile": TILE,
                 "items": items, "counts": counts, "ms": round(ms, 1), "voxels": int(r["xyz"].shape[0])}
        with self.lock:
            self.scene = scene
        return scene

    def _posts(self, cnt, zmax, zmin, zsum, csum, zfill, cls, world, ego_xy):
        """Poles, traffic signs and traffic lights."""
        c = self.cell
        tot = cnt[G_POLE] + cnt[G_LIGHT] + cnt[G_SIGN]
        mask = (tot > 0).astype(np.uint8)
        if not mask.any():
            return []
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3, 3), np.uint8)), connectivity=8)
        lab = np.where(mask > 0, lab, 0).ravel()
        G = mask.shape[0]
        iy, ix = np.divmod(np.arange(G * G, dtype=np.float64), G)
        iy, ix = iy.reshape(G, G), ix.reshape(G, G)

        def per(v):
            return np.bincount(lab, weights=np.asarray(v, np.float64).ravel(), minlength=n)
        w = tot
        W = per(w)
        P, Lt, S = per(cnt[G_POLE]), per(cnt[G_LIGHT]), per(cnt[G_SIGN])
        wall_near = per(_box(cnt[G_BLD] + cnt[G_WALL] + cnt[G_FENCE], 3) * mask)      # a patch on a facade?
        bottom = np.full(n, np.inf)
        zlo = np.min(np.stack([zmin[G_POLE], zmin[G_LIGHT], zmin[G_SIGN]]), 0)
        np.minimum.at(bottom, lab, np.where(np.isfinite(zlo), zlo, np.inf).ravel())
        cx, cy = per(w * ix) / np.maximum(W, 1e-9), per(w * iy) / np.maximum(W, 1e-9)
        top = np.full(n, -np.inf)
        zall = np.max(np.stack([zmax[G_POLE], zmax[G_LIGHT], zmax[G_SIGN]]), 0).ravel()
        np.maximum.at(top, lab, np.where(np.isfinite(zall), zall, -np.inf))
        gz = per(w * zfill) / np.maximum(W, 1e-9)
        head_s = per(zsum[G_SIGN]) / np.maximum(S, 1e-9)
        head_l = per(zsum[G_LIGHT]) / np.maximum(Lt, 1e-9)
        col_s = np.stack([per(csum[G_SIGN, ..., k]) for k in range(3)], 1) / np.maximum(S, 1e-9)[:, None]
        # orientation of a sign plate: its long axis (the cells of sign votes), the face towards the car's side
        sxx, syy, sxy = per(cnt[G_SIGN] * ix * ix), per(cnt[G_SIGN] * iy * iy), per(cnt[G_SIGN] * ix * iy)
        sx_, sy_ = per(cnt[G_SIGN] * ix), per(cnt[G_SIGN] * iy)
        out = []
        for l in range(1, n):
            if W[l] < 4 or max(stats[l, 2], stats[l, 3]) * c > 3.5:        # too few votes / too big for a post
                continue
            if wall_near[l] > 1.5 * W[l]:                                 # mislabelled voxels on a wall
                continue
            h = float(top[l] - gz[l])
            if not np.isfinite(h):
                continue
            span = float(top[l] - bottom[l])
            if Lt[l] >= 3 and Lt[l] >= 0.12 * W[l]:
                kind, head = "traffic_light", float(head_l[l] - gz[l])
            elif S[l] >= 3 and S[l] >= 0.12 * W[l]:
                kind, head = "traffic_sign", float(head_s[l] - gz[l])
            elif h >= 1.5 and P[l] >= 3 and span >= 1.2:
                kind, head = "pole", None
            else:
                continue
            x, y = world(cx[l], cy[l])
            d = {"kind": kind, "x": float(x), "y": float(y), "z": float(gz[l]), "h": max(h, 0.5)}
            to_car = math.atan2(ego_xy[1] - y, ego_xy[0] - x)
            if kind == "traffic_sign":
                d["head"] = head
                d["color"] = col_s[l].clip(0, 255).round().astype(int).tolist()
                yaw = to_car
                if S[l] >= 3:                                             # plate axis from its cells
                    mx_, my_ = sx_[l] / S[l], sy_[l] / S[l]
                    cxx, cyy, cxy = sxx[l] / S[l] - mx_ ** 2, syy[l] / S[l] - my_ ** 2, sxy[l] / S[l] - mx_ * my_
                    ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
                    if ev[1] > 1.5 * max(ev[0], 1e-6):
                        nx, ny = -evec[1, 1], evec[0, 1]                 # normal to the plate's long axis
                        yaw = math.atan2(ny, nx)
                        if math.cos(yaw - to_car) < 0:
                            yaw += math.pi
                d["yaw"] = yaw
            elif kind == "traffic_light":
                d["head"] = head
                d["yaw"] = to_car
            out.append(d)
        return out

    def _vegetation(self, cnt, zmax, zmin, csum, zfill, world):
        """Trees (tall, compact; crowns that touch split at their tops) and bushes / hedges (low)."""
        c = self.cell
        v = cnt[G_VEG]
        solid = cnt[G_BLD] + cnt[G_WALL] + cnt[G_FENCE]
        mask = ((v > 0) & (v >= 0.5 * solid)).astype(np.uint8)          # not a mislabelled patch on a facade
        if not mask.any():
            return []
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        hgt = np.where(np.isfinite(zmax[G_VEG]), zmax[G_VEG] - zfill, 0.0).astype(np.float32)
        out = []
        for l in range(1, n):
            x0, y0, w_, h_, area = stats[l]
            if area < 2:
                continue
            sl = (slice(y0, y0 + h_), slice(x0, x0 + w_))
            m = (lab[sl] == l) & (mask[sl] > 0)
            if v[sl][m].sum() < 6:                                        # a few stray voxels
                continue
            hh = np.where(m, hgt[sl], 0.0)
            col_w = v[sl][m].sum()
            col = (np.stack([csum[G_VEG, ..., k][sl][m].sum() for k in range(3)]) / max(col_w, 1e-6)).clip(0, 255)
            col = col.round().astype(int).tolist()
            H = float(hh.max())
            ext = max(w_, h_) * c
            if H < 2.2:                                                   # bush / hedge: a box
                if area < 3:
                    continue
                pts = np.argwhere(m)[:, ::-1].astype(np.float32) + np.array([x0, y0], np.float32)
                (cx, cy), (bw, bh), ang = cv2.minAreaRect(pts)
                x, y = world(cx, cy)
                L, W = max(bw, bh, 1) * c, max(min(bw, bh), 1) * c
                yaw = math.radians(ang) + (0 if bw >= bh else math.pi / 2)
                out.append({"kind": "bush", "x": float(x), "y": float(y), "z": float(zfill[int(cy), int(cx)]),
                            "h": max(H, 0.4), "L": L, "W": W, "yaw": yaw, "color": col})
                continue
            if ext <= 7.5:
                peaks = [np.unravel_index(int(np.argmax(hh)), hh.shape)]
            else:                                                         # a row of crowns: split at the tops
                k = max(3, int(round(3.0 / c)) | 1)
                mx = cv2.dilate(hh.astype(np.float32), np.ones((k, k), np.uint8))
                pk = np.argwhere((hh >= mx - 1e-4) & (hh >= 2.2) & m)
                peaks = []
                for p in sorted(pk.tolist(), key=lambda q: -hh[q[0], q[1]]):
                    if all(math.hypot(p[0] - q[0], p[1] - q[1]) * c > 2.5 for q in peaks):
                        peaks.append(tuple(p))
            for py, px in peaks:
                yy, xx = np.nonzero(m)
                d2 = (yy - py) ** 2 + (xx - px) ** 2
                if len(peaks) > 1:                                        # cells nearest to this top
                    others = [q for q in peaks if q != (py, px)]
                    dmin = np.min([(yy - q[0]) ** 2 + (xx - q[1]) ** 2 for q in others], 0)
                    own = d2 <= dmin
                    yy, xx, d2 = yy[own], xx[own], d2[own]
                r_cells = math.sqrt(len(yy) / math.pi)
                wgt = v[sl][yy, xx] + 1e-3
                low = (zmin[G_VEG][sl][yy, xx] - zfill[sl][yy, xx]) < 1.8          # the trunk, where it shows:
                if low.sum() >= 1 and len(peaks) == 1:                        # the crown is only seen from the
                    yy, xx, wgt = yy[low], xx[low], wgt[low]                    # street side
                cx = float((xx * wgt).sum() / wgt.sum()) + x0
                cy = float((yy * wgt).sum() / wgt.sum()) + y0
                x, y = world(cx, cy)
                gz = float(zfill[int(round(cy)), int(round(cx))])
                out.append({"kind": "tree", "x": float(x), "y": float(y), "z": gz, "h": float(hh[py, px]),
                            "r": float(np.clip(r_cells * c, 0.8, 5.0)), "color": col})
        return out

    def _tiles(self, cls, zg, zfill, ox, oy, nt, ego_xy):
        """Updates self.tiles: a tile changes when > 1 % of its cells changed class or a height moved > 4 cm."""
        c = self.cell
        TM = TILE * c
        tx0, ty0 = int(round(ox / TM)), int(round(oy / TM))
        zcm = np.where(np.isfinite(zg), zg, zfill) * 100.0
        seen = set()
        for j in range(nt):
            for i in range(nt):
                key = (tx0 + i, ty0 + j)
                tc = cls[j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE]
                if not tc.any():
                    continue
                seen.add(key)
                tz = np.clip(np.round(zcm[j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE]), -32000, 32000)
                tz = np.where(tc > 0, tz, 0).astype(np.int16)
                old = self.tiles.get(key)
                if old is not None:
                    both = (old["cls"] > 0) & (tc > 0)
                    dz = np.abs(old["z"].astype(np.int32) - tz.astype(np.int32))[both]
                    if np.mean(old["cls"] != tc) <= 0.01 and (dz.size == 0 or dz.max() <= 4):
                        old["empty"] = 0
                        continue
                with self.lock:
                    self.tile_ver += 1
                    self.tiles[key] = {"ver": self.tile_ver, "cls": tc.copy(), "z": tz,
                                       "payload": pack_tile(key[0], key[1], c, tc, tz), "empty": 0}
                    self.removed.pop(key, None)
        ex, ey = ego_xy
        with self.lock:
            for key in list(self.tiles):
                if key in seen:
                    continue
                cx, cy = (key[0] + 0.5) * TM, (key[1] + 0.5) * TM
                t = self.tiles[key]
                t["empty"] += 1
                if math.hypot(cx - ex, cy - ey) > self.radius + TM or t["empty"] >= 3:
                    del self.tiles[key]
                    self.removed[key] = time.monotonic()
            old = time.monotonic() - 30.0                            # clients drop far tiles themselves anyway
            for key in [k for k, t in self.removed.items() if t < old]:
                del self.removed[key]


def base_set():
    return (SEM["road"], SEM["sidewalk"], SEM["terrain"])


__all__ = ["SceneBuilder", "EntityTracker", "merge_segments", "pack_tile", "pack_tile_remove", "TILE", "MSG_GROUND",
           "MSG_GROUND_REMOVE"]
