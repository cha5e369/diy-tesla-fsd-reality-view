"""A synthetic street for testing the live pipeline without cameras or models: an endless road with lane marks and
sidewalks; building fronts of different heights with windows, separated by alleys closed by fences, a second row of
buildings behind; parked cars, poles, trees, traffic signs and traffic lights; moving traffic (a lead car, oncoming
cars and trucks, a cyclist with a rider, pedestrians). Rendered by ray casting in numpy, with ground truth for every
pixel: depth (z along the optical axis, as a depth network reports it), the class code of what moves (rv/segment.py),
the semantic class (rv/live/semantics.py) and the true ego pose. The tests also ask the world itself for the truth:
static_entities() (what the scene should find), semantic_at() and surface_distance() (what the map should contain).

  SyntheticSource("front", world, mount_to_T(x=1.9, z=1.4), hfov=90, size=(384, 216), fps=10)
"""
import math
import threading
import time

import numpy as np

from .camera import Source
from .semantics import SEM

CODE = {"person": 2, "bicycle": 3, "car": 4, "truck": 8}
ROAD_Y, SIDE_Z = 5.0, 0.15          # road |y| < 5 at z = 0, sidewalks beyond at z = 0.15
FRONT_Y, BACK_Y = 9.0, 15.0         # building fronts, the row behind (seen through the alleys and above low fronts)
BLOCK, ALLEY = 25.0, 4.0            # a block: 21 m of building, then a 4 m alley closed by a 2 m fence
FENCE_H = 2.0


def _hash2(a, b):
    """Deterministic pseudo-random 0..1 per integer cell (vectorised)."""
    h = (np.asarray(a).astype(np.int64) * 73856093) ^ (np.asarray(b).astype(np.int64) * 19349663)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def front_height(b, side):
    """Height of the building front of block b (x in [25 b, 25 b + 21)) on side +1 (left) / -1 (right)."""
    return 6.0 + 14.0 * _hash2(b, np.asarray(side) * 3 + 11)


def back_height(b, side):
    """Height of the back row's block b (x in [25 b - 12.5, 25 b + 12.5))."""
    return 10.0 + 14.0 * _hash2(b, np.asarray(side) * 5 + 29)


class SyntheticWorld:
    def __init__(self, speed=8.0, weave=1.2, lane_y=-1.8, start_x=0.0, stop=None):
        """speed m/s along +x; the car weaves +-weave m around lane_y (so the odometry sees turns as well).
        stop=(t0, t1): stand still between those times (tests stationary handling)."""
        self.speed, self.weave, self.lane_y, self.start_x, self.stop = speed, weave, lane_y, start_x, stop
        self.t0 = time.monotonic()

    # ---- motion
    def _x(self, t):
        if self.stop is None:
            return self.start_x + self.speed * t
        a, b = self.stop
        moving = min(t, a) + max(0.0, t - b)
        return self.start_x + self.speed * moving

    def ego_pose(self, t):
        """T_world_ego (x forward, y left, z up; origin on the road)."""
        x = self._x(t)
        y = self.lane_y + self.weave * math.sin(x / 25.0)
        dy = self.weave / 25.0 * math.cos(x / 25.0)
        yaw = math.atan(dy)
        c, s = math.cos(yaw), math.sin(yaw)
        T = np.eye(4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = (x, y, 0.0)
        return T

    def dynamic_boxes(self, t):
        """[(centre xyz, (L, W, H), yaw, rgb, class code, semantic class)] of the moving things at time t."""
        ex = self._x(t)
        out = []
        lead = ex + 16.0 + 4.0 * math.sin(0.35 * t)                                  # lead car in our lane
        out.append(((lead, self.lane_y + self.weave * math.sin(lead / 25.0), 0.74), (4.5, 1.85, 1.48), 0.0,
                    (190, 35, 35), CODE["car"], SEM["car"]))
        period = 150.0                                                               # oncoming traffic
        for k in range(2):
            ox = ex + 90.0 - ((t * 22.0 + k * period / 2) % period)
            out.append(((ox, 1.8, 0.92), (5.4, 2.1, 1.85), math.pi, (230, 230, 235),
                        CODE["truck"] if k else CODE["car"], SEM["truck"] if k else SEM["car"]))
        cy = ex + 6.0 + 30.0 - ((t * 3.0) % 60.0)                                     # cyclist, slower than us
        out.append(((cy, -4.0, 0.55), (1.8, 0.5, 1.0), 0.0, (30, 160, 70), CODE["bicycle"], SEM["bicycle"]))
        out.append(((cy, -4.0, 1.45), (0.5, 0.42, 0.8), 0.0, (235, 130, 40), CODE["person"], SEM["rider"]))
        for k, (side, v) in enumerate(((1, 1.3), (-1, -1.1), (1, -1.4))):           # pedestrians on the sidewalks
            px = ex + 40.0 - ((t * (8.0 - v) + k * 23.0) % 80.0)
            out.append(((px, side * (6.6 + 0.6 * k), 1.02), (0.45, 0.5, 1.75), 0.0 if v > 0 else math.pi,
                        [(60, 70, 160), (150, 40, 60), (40, 120, 110)][k], CODE["person"], SEM["person"]))
        return out

    def static_boxes(self, x0, x1):
        """[(centre, size, yaw, rgb, class code, semantic class, kind)] between x0 and x1. kind names the object a
        box belongs to for the ground truth (static_entities)."""
        out = []
        for k in range(int(math.floor(x0 / 23.0)), int(math.ceil(x1 / 23.0)) + 1):  # parked cars, both kerbs
            for side, off in ((-1, 0.0), (1, 11.0)):
                x = k * 23.0 + off
                r = _hash2(np.array([k]), np.array([side + 5]))[0]
                if r < 0.25:
                    continue
                col = [(40, 90, 170), (220, 220, 225), (30, 30, 34), (200, 160, 40), (120, 125, 130)][int(r * 97) % 5]
                out.append(((x, side * 4.3, 0.72), (4.4, 1.8, 1.44), 0.0, col, CODE["car"], SEM["car"], "parked_car"))
        for k in range(int(math.floor(x0 / 17.0)), int(math.ceil(x1 / 17.0)) + 1):  # poles and trees
            x = k * 17.0 + 5.0
            out.append(((x, -6.2, 2.5), (0.25, 0.25, 5.0), 0.0, (110, 110, 115), 0, SEM["pole"], "pole"))
            out.append(((x + 8.0, 6.4, 1.4), (0.35, 0.35, 2.8), 0.0, (95, 65, 40), 0, SEM["vegetation"], "tree"))
            out.append(((x + 8.0, 6.4, 3.9), (2.6, 2.6, 2.2), 0.0, (55, 125, 60), 0, SEM["vegetation"], "tree"))
        for k in range(int(math.floor(x0 / 34.0)), int(math.ceil(x1 / 34.0)) + 1):  # traffic signs, facing us
            x = k * 34.0 + 11.0
            out.append(((x, -5.5, 1.35), (0.08, 0.08, 2.7), 0.0, (150, 150, 155), 0, SEM["pole"], "traffic_sign"))
            out.append(((x, -5.5, 2.55), (0.06, 0.8, 0.8), 0.0, (30, 80, 170), 0, SEM["traffic_sign"], "traffic_sign"))
        for k in range(int(math.floor(x0 / 68.0)), int(math.ceil(x1 / 68.0)) + 1):  # traffic lights
            x = k * 68.0 + 38.0
            out.append(((x, 5.6, 1.7), (0.14, 0.14, 3.4), 0.0, (60, 62, 66), 0, SEM["pole"], "traffic_light"))
            out.append(((x, 5.6, 3.85), (0.32, 0.36, 0.95), 0.0, (24, 25, 28), 0, SEM["traffic_light"],
                        "traffic_light"))
        return out

    # ---- ground truth for the tests
    def static_entities(self, x0, x1):
        """What the scene should find between x0 and x1: [{"kind", "x", "y", "h"}] for poles, traffic signs, traffic
        lights, trees and parked cars; [{"kind": "building" | "fence", "x0", "x1", "y", "h"}] for the building
        fronts (|y| = 9), the row behind (|y| = 15) and the alley fences."""
        ents = {}
        for c, size, yaw, rgb, code, sem, kind in self.static_boxes(x0, x1):
            if not (x0 <= c[0] <= x1):
                continue
            key = (kind, round(c[0], 2), round(c[1], 2))
            top = c[2] + size[2] / 2
            if key in ents:
                ents[key]["h"] = max(ents[key]["h"], top)
            else:
                ents[key] = {"kind": kind, "x": c[0], "y": c[1], "h": top}
        out = list(ents.values())
        for side in (1, -1):
            for b in range(int(math.floor(x0 / BLOCK)), int(math.ceil(x1 / BLOCK)) + 1):
                bx0, bx1 = b * BLOCK, b * BLOCK + BLOCK - ALLEY
                if bx1 >= x0 and bx0 <= x1:
                    out.append({"kind": "building", "x0": bx0, "x1": bx1, "y": side * FRONT_Y,
                                "h": float(front_height(b, side))})
                    out.append({"kind": "fence", "x0": bx1, "x1": bx1 + ALLEY, "y": side * FRONT_Y, "h": FENCE_H})
                cx0, cx1 = b * BLOCK - BLOCK / 2, b * BLOCK + BLOCK / 2
                if cx1 >= x0 and cx0 <= x1:
                    out.append({"kind": "building_back", "x0": cx0, "x1": cx1, "y": side * BACK_Y,
                                "h": float(back_height(b, side))})
        return out

    def _surfaces(self, P, boxes=True):
        """(distance to the nearest static surface, its semantic class) for world points P (N, 3)."""
        P = np.asarray(P, np.float64)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        ay = np.abs(y)
        side = np.where(y >= 0, 1, -1)
        best = np.full(len(P), np.inf)
        cls = np.zeros(len(P), np.uint8)

        def cand(dist, c):
            m = dist < best
            best[m] = dist[m]
            cls[m] = c[m] if np.ndim(c) else c

        def rect(dy, dx_out, z0, z1):
            dz = np.maximum(np.maximum(z0 - z, z - z1), 0.0)
            return np.sqrt(dy ** 2 + dx_out ** 2 + dz ** 2)

        mark = ((ay < 0.09) & ((x % 6.0) < 3.0)) | (np.abs(ay - 4.75) < 0.09)
        cand(np.where(ay < ROAD_Y, np.abs(z), np.sqrt((ay - ROAD_Y) ** 2 + z ** 2)),
             np.where(mark, SEM["lane_marking"], SEM["road"]))
        cand(np.where((ay >= ROAD_Y) & (ay < BACK_Y), np.abs(z - SIDE_Z), np.inf), SEM["sidewalk"])
        b = np.floor(x / BLOCK)
        xm = x - b * BLOCK
        in_bld = xm < BLOCK - ALLEY
        dx_bld = np.where(in_bld, 0.0, np.minimum(xm - (BLOCK - ALLEY), BLOCK - xm))
        dx_fen = np.where(in_bld, np.minimum(BLOCK - ALLEY - xm, xm), 0.0)
        cand(rect(ay - FRONT_Y, dx_bld, SIDE_Z, front_height(b, side)), SEM["building"])
        cand(rect(ay - FRONT_Y, dx_fen, SIDE_Z, FENCE_H), SEM["fence"])
        bb = np.floor((x + BLOCK / 2) / BLOCK)
        cand(rect(ay - BACK_Y, 0.0, SIDE_Z, back_height(bb, side)), SEM["building"])
        if boxes and len(P):
            for c, size, yaw, rgb, code, sem, kind in self.static_boxes(x.min() - 5, x.max() + 5):
                cs, sn = math.cos(yaw), math.sin(yaw)
                q = P - np.asarray(c)
                lx, ly = q[:, 0] * cs + q[:, 1] * sn, -q[:, 0] * sn + q[:, 1] * cs
                d = np.sqrt(np.maximum(np.abs(lx) - size[0] / 2, 0) ** 2 + np.maximum(np.abs(ly) - size[1] / 2, 0) ** 2
                            + np.maximum(np.abs(q[:, 2]) - size[2] / 2, 0) ** 2)
                cand(d, sem)
        return best, cls

    def semantic_at(self, P, tol=0.3):
        """True semantic class of the surface nearest to each world point (0 where none is within tol m)."""
        d, c = self._surfaces(P)
        return np.where(d < tol, c, 0).astype(np.uint8)

    def surface_distance(self, P, boxes=True):
        """Distance from world points (N, 3) to the nearest static surface of the street."""
        return self._surfaces(P, boxes)[0]

    # ---- rendering
    def render(self, T_world_cam, K, w, h, t, max_dist=150.0):
        """-> rgb uint8 (h, w, 3), depth float32 (h, w) (z along the optical axis, 0 = sky / beyond max_dist),
        class codes of moving things uint8 (h, w), semantic classes uint8 (h, w)."""
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)   # OpenCV centres
        R = T_world_cam[:3, :3].astype(np.float32)
        o = T_world_cam[:3, 3].astype(np.float32)
        d = dc.reshape(-1, 3) @ R.T                      # world ray directions with camera z = 1 (param = depth)
        n = d.shape[0]
        best = np.full(n, np.inf, np.float32)
        col = np.zeros((n, 3), np.float32)
        lab = np.zeros(n, np.uint8)
        sem = np.full(n, SEM["sky"], np.uint8)
        shade = np.ones(n, np.float32)

        def take(tv, ok, colour, code=0, sh=None, idx=None, cls=0):
            """tv / ok over the rays `idx` (all rays if None); colour(m) (and cls(m) when callable) get the mask of
            the rays that win."""
            b = best if idx is None else best[idx]
            m = ok & (tv > 0.05) & (tv < b) & (tv < max_dist)
            if not m.any():
                return
            sel = m if idx is None else idx[m]
            best[sel] = tv[m]
            col[sel] = colour(m)
            lab[sel] = code
            sem[sel] = cls(m) if callable(cls) else cls
            shade[sel] = 1.0 if sh is None else (sh[m] if np.ndim(sh) else sh)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # road (z = 0) between the kerbs, sidewalks (z = 0.15) outside (up to the back row, behind the alleys)
            dn = np.nonzero(d[:, 2] < -1e-6)[0]                       # only rays looking down reach the ground
            dd = d[dn]
            tz = -o[2] / dd[:, 2]
            P = o + dd * tz[:, None]
            road = np.abs(P[:, 1]) < ROAD_Y

            def paint(m):
                x, y = P[m, 0], P[m, 1]
                return ((np.abs(y) < 0.09) & ((x % 6.0) < 3.0)) | (np.abs(np.abs(y) - 4.75) < 0.09)

            def road_col(m):
                x, y = P[m, 0], P[m, 1]
                c = 70 + 22 * _hash2(np.floor(x / 0.35), np.floor(y / 0.35))[:, None] + np.zeros((1, 3))
                c[paint(m)] = (225, 225, 210)
                return c
            take(tz, road, road_col, idx=dn, cls=lambda m: np.where(paint(m), SEM["lane_marking"], SEM["road"]))
            ts = (SIDE_Z - o[2]) / dd[:, 2]
            P2 = o + dd * ts[:, None]
            side = (np.abs(P2[:, 1]) >= ROAD_Y) & (np.abs(P2[:, 1]) < BACK_Y)

            def side_col(m):
                x, y = P2[m, 0], P2[m, 1]
                tile = ((np.floor(x / 1.2) + np.floor(y / 1.2)) % 2)[:, None]
                return 140 + 18 * tile + 14 * _hash2(np.floor(x / 0.6), np.floor(y / 0.6))[:, None]
            take(ts, side, side_col, idx=dn, cls=SEM["sidewalk"])
            for sd in (1, -1):
                ix = np.nonzero(d[:, 1] * sd > 1e-6)[0]               # only rays heading towards this side
                if not len(ix):
                    continue
                ds = d[ix]
                ty = (sd * FRONT_Y - o[1]) / ds[:, 1]                 # building fronts with windows; fences
                P3 = o + ds * ty[:, None]
                b = np.floor(P3[:, 0] / BLOCK)
                xm = P3[:, 0] - b * BLOCK
                zz = P3[:, 2]
                up = (zz > SIDE_Z) & (zz < 24.0)
                front = up & (xm < BLOCK - ALLEY) & (zz < front_height(b, sd))

                def wall_col(m, P3=P3, sd=sd, key=0):
                    x, z = P3[m, 0], P3[m, 2]
                    bb = np.floor(x / BLOCK)
                    hue = _hash2(bb, np.full_like(bb, (3 if sd > 0 else 7) + key))
                    base = np.stack([150 + 70 * hue, 120 + 60 * _hash2(bb, bb + 1 + key), 90 + 80 * (1 - hue)], 1)
                    u_, v_ = x % 3.0, z % 3.2
                    win = (u_ > 0.7) & (u_ < 2.3) & (v_ > 1.0) & (v_ < 2.6) & (z > 2.5)
                    base[win] = np.stack([50 + 30 * _hash2(np.floor(x / 3), np.floor(z / 3.2))] * 3, 1)[win] + \
                        np.array([0, 20, 45])
                    door = (z < 2.3) & ((x % BLOCK) > 11) & ((x % BLOCK) < 12.6)
                    base[door] = (60, 45, 35)
                    return base + 10 * _hash2(np.floor(x / 0.5), np.floor(z / 0.5))[:, None]
                take(ty, front, wall_col, sh=0.92, idx=ix, cls=SEM["building"])
                fence = up & (xm >= BLOCK - ALLEY) & (zz < FENCE_H)

                def fence_col(m, P3=P3):
                    slat = ((P3[m, 0] * 8.0) % 1.0 < 0.35)[:, None]
                    return np.array([[74, 82, 76]]) - 22 * slat
                take(ty, fence, fence_col, idx=ix, cls=SEM["fence"])
                behind = ix[best[ix] > ty]                            # the row behind: only where nothing is nearer
                if len(behind):
                    db = d[behind]
                    tb = (sd * BACK_Y - o[1]) / db[:, 1]
                    P4 = o + db * tb[:, None]
                    b4 = np.floor((P4[:, 0] + BLOCK / 2) / BLOCK)
                    back = (P4[:, 2] > SIDE_Z) & (P4[:, 2] < back_height(b4, sd))
                    take(tb, back, lambda m, P4=P4, sd=sd: wall_col(m, P4, sd, 5), sh=0.84, idx=behind,
                         cls=SEM["building"])
            # boxes: only those in front of the camera, and only the rays inside each one's projected rectangle
            Rcw = R.T
            for c, size, yaw, rgb, code, scls, *_ in self.static_boxes(o[0] - 60.0, o[0] + 110.0) + \
                    self.dynamic_boxes(t):
                rect = self._rect(Rcw, o, K, w, h, c, size, yaw, max_dist)
                if rect is None:
                    continue
                r0, r1, c0, c1 = rect
                idx = (np.arange(r0, r1)[:, None] * w + np.arange(c0, c1)[None]).reshape(-1)
                self._box(o, d[idx], c, size, yaw, rgb, code, lambda tv, ok, colour, code=0, sh=None, idx=idx,
                          scls=scls: take(tv, ok, colour, code, sh, idx, scls))
        hit = np.isfinite(best)
        z = np.where(hit, best, 0.0).astype(np.float32)
        yy = (v.reshape(-1) / h)
        col[~hit] = np.stack([110 + 90 * yy[~hit], 150 + 70 * yy[~hit], 210 + 25 * yy[~hit]], 1)
        col = col * shade[:, None]
        return (np.clip(col, 0, 255).astype(np.uint8).reshape(h, w, 3), z.reshape(h, w), lab.reshape(h, w),
                sem.reshape(h, w))

    @staticmethod
    def _rect(Rcw, o, K, w, h, c, size, yaw, max_dist):
        """Pixel rectangle (r0, r1, c0, c1) a box can cover, or None when it is behind / outside / too far."""
        L, W, H = size
        cs, sn = math.cos(yaw), math.sin(yaw)
        ex = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                      np.float32)
        Rw = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]], np.float32)
        pc = (np.asarray(c, np.float32) + ex @ Rw.T - o) @ Rcw.T
        if (pc[:, 2] < 0.1).all() or pc[:, 2].min() > max_dist:
            return None
        if (pc[:, 2] < 0.1).any():                    # straddles the camera plane: be generous
            return 0, h, 0, w
        uu = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
        vv = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        c0, c1 = int(max(0, math.floor(uu.min()))), int(min(w, math.ceil(uu.max()) + 1))
        r0, r1 = int(max(0, math.floor(vv.min()))), int(min(h, math.ceil(vv.max()) + 1))
        if c0 >= c1 or r0 >= r1:
            return None
        return r0, r1, c0, c1

    @staticmethod
    def _box(o, d, c, size, yaw, rgb, code, take):
        """Ray / oriented-box intersection (slab test in the box's frame), shaded by the face normal."""
        L, W, H = size
        cs, sn = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]], np.float32)      # world -> box
        ob = Rb @ (o - np.asarray(c, np.float32))
        db = d @ Rb.T
        half = np.array([L / 2, W / 2, H / 2], np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / db
            t1 = (-half - ob) * inv
            t2 = (half - ob) * inv
        tn = np.minimum(t1, t2)
        tmin = np.fmax.reduce(tn, axis=1)                          # fmax / fmin skip the NaNs (0 x inf)
        tmax = np.fmin.reduce(np.maximum(t1, t2), axis=1)
        ok = (tmax >= tmin) & (tmax > 0.05)
        if not ok.any():
            return
        face = np.argmax(np.where(np.isnan(tn), -np.inf, tn), axis=1)    # axis of the entry face
        sh = np.where(face == 2, 1.08, np.where(face == 0, 0.86, 0.95)).astype(np.float32)
        base = np.asarray(rgb, np.float32)

        def colour(m):
            out = np.tile(base, (int(m.sum()), 1))
            if code in (CODE["car"], CODE["truck"]):
                pz = (ob[2] + db[m, 2] * tmin[m]) / H + 0.5             # glass band on vehicles
                out[(pz > 0.62) & (pz < 0.9)] = (35, 45, 60)
            return out
        take(tmin, ok, colour, code, sh)


class SyntheticRig:
    """The synthetic cameras of one world rendered on one thread and one clock, like a rig of cameras that are not
    synchronised: camera k's frame is `phase` seconds older than the main camera's (so the pipeline's motion
    compensation is exercised). The next frames are rendered once the pipeline has taken the main camera's last one
    (taken = its sequence number), at most `fps` times a second: a busy CPU renders no frame for nothing. The
    secondary cameras are rendered before the main one, whose frame starts the pipeline."""

    def __init__(self, world, fps=10.0):
        self.world, self.fps = world, float(fps)
        self.sources = []
        self._stop = threading.Event()
        self._thread = None

    def add(self, src):
        src.rig = src.phase = None
        src.rig = self
        src.phase = 0.0 if not self.sources else (0.037 * len(self.sources)) % (1.0 / self.fps)
        self.sources.append(src)

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="synthetic-rig", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        dt = 1.0 / self.fps
        nxt = time.monotonic()
        main = self.sources[0]
        while not self._stop.is_set():
            now = time.monotonic()
            if now < nxt:                                                  # at most fps
                time.sleep(nxt - now)
            while not self._stop.is_set():                                 # until the pipeline took the last one
                f = main.slot.latest()
                if f is None or main.taken >= f.seq or time.monotonic() - f.t > 1.0:
                    break
                time.sleep(0.003)
            t_cap = time.monotonic()
            for src in self.sources[1:] + [main]:
                tk = t_cap - src.phase
                rgb, z, lab, sem, T_we = src.render_at(tk - self.world.t0)
                src._put(t=tk, rgb=rgb, depth=z, labels=lab, sem=sem, gt_pose=T_we)
            nxt = t_cap + dt


class SyntheticSource(Source):
    """One camera on the synthetic car: renders at `fps` in real time (frames carry ground-truth depth, class codes,
    semantic classes and the true ego pose); in a SyntheticRig, on the rig's clock."""
    kind = "synthetic"

    def __init__(self, name, world, T_ego_cam, hfov=90.0, size=(384, 216), fps=10.0, depth_bias=1.0,
                 depth_noise=0.0, seed=0):
        super().__init__(name)
        self.world, self.T_ego_cam = world, np.asarray(T_ego_cam, np.float64)
        self.size, self.fps = (int(size[0]), int(size[1])), float(fps)
        w, h = self.size
        f = w / 2 / math.tan(math.radians(hfov) / 2)
        self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        self.depth_bias, self.depth_noise = depth_bias, depth_noise
        self.rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self.rig, self.phase, self.taken = None, 0.0, 0

    def start(self):
        if self.rig is not None:
            self.rig.start()
            return self
        return super().start()

    def stop(self):
        if self.rig is not None:
            self.rig.stop()
        super().stop()

    def render_at(self, t):
        T_we = self.world.ego_pose(t)
        rgb, z, lab, sem = self.world.render(T_we @ self.T_ego_cam, self.K, self.size[0], self.size[1], t)
        if self.depth_bias != 1.0 or self.depth_noise:
            z = z * self.depth_bias * (1 + self.depth_noise * self.rng.standard_normal(z.shape).astype(np.float32))
        return rgb, z.astype(np.float32), lab, sem, T_we

    def _run(self):
        dt = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < nxt:
                time.sleep(nxt - now)
            t_cap = time.monotonic()
            rgb, z, lab, sem, T_we = self.render_at(t_cap - self.world.t0)
            self._put(t=t_cap, rgb=rgb, depth=z, labels=lab, sem=sem, gt_pose=T_we)
            nxt = max(nxt + dt, time.monotonic() - dt)
