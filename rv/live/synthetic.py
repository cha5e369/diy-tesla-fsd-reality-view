"""A synthetic street for testing the live pipeline without cameras or models: an endless road with lane marks,
sidewalks, building fronts with windows, parked cars, poles and trees, plus moving traffic (a lead car, oncoming
cars, a cyclist with a rider). Rendered by ray casting in numpy, with ground-truth depth (z along the optical axis,
as a depth network reports it), class codes (rv/segment.py) for the moving things and the true ego pose.

  SyntheticSource("front", world, mount_to_T(x=1.9, z=1.4), hfov=90, size=(384, 216), fps=10)
"""
import math
import threading
import time

import numpy as np

from .camera import Source

CODE = {"person": 2, "bicycle": 3, "car": 4, "truck": 8}


def _hash2(a, b):
    """Deterministic pseudo-random 0..1 per integer cell (vectorised)."""
    h = (a.astype(np.int64) * 73856093) ^ (b.astype(np.int64) * 19349663)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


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
        """[(centre xyz, (L, W, H), yaw, rgb, class code)] of the moving things at time t."""
        ex = self._x(t)
        out = []
        lead = ex + 16.0 + 4.0 * math.sin(0.35 * t)                                  # lead car in our lane
        out.append(((lead, self.lane_y + self.weave * math.sin(lead / 25.0), 0.74), (4.5, 1.85, 1.48), 0.0,
                    (190, 35, 35), CODE["car"]))
        period = 150.0                                                               # oncoming traffic
        for k in range(2):
            ox = ex + 90.0 - ((t * 22.0 + k * period / 2) % period)
            out.append(((ox, 1.8, 0.92), (5.4, 2.1, 1.85), math.pi, (230, 230, 235), CODE["truck"] if k else CODE["car"]))
        cy = ex + 6.0 + 30.0 - ((t * 3.0) % 60.0)                                     # cyclist, slower than us
        out.append(((cy, -4.0, 0.55), (1.8, 0.5, 1.0), 0.0, (30, 160, 70), CODE["bicycle"]))
        out.append(((cy, -4.0, 1.45), (0.5, 0.42, 0.8), 0.0, (235, 130, 40), CODE["person"]))
        return out

    def static_boxes(self, x0, x1):
        out = []
        for k in range(int(math.floor(x0 / 23.0)), int(math.ceil(x1 / 23.0)) + 1):  # parked cars, both kerbs
            for side, off in ((-1, 0.0), (1, 11.0)):
                x = k * 23.0 + off
                r = _hash2(np.array([k]), np.array([side + 5]))[0]
                if r < 0.25:
                    continue
                col = [(40, 90, 170), (220, 220, 225), (30, 30, 34), (200, 160, 40), (120, 125, 130)][int(r * 97) % 5]
                out.append(((x, side * 4.3, 0.72), (4.4, 1.8, 1.44), 0.0, col, 0))
        for k in range(int(math.floor(x0 / 17.0)), int(math.ceil(x1 / 17.0)) + 1):  # poles and trees
            x = k * 17.0 + 5.0
            out.append(((x, -6.2, 2.5), (0.25, 0.25, 5.0), 0.0, (110, 110, 115), 0))
            out.append(((x + 8.0, 6.4, 1.4), (0.35, 0.35, 2.8), 0.0, (95, 65, 40), 0))
            out.append(((x + 8.0, 6.4, 3.9), (2.6, 2.6, 2.2), 0.0, (55, 125, 60), 0))
        return out

    # ---- rendering
    def render(self, T_world_cam, K, w, h, t, max_dist=150.0):
        """-> rgb uint8 (h, w, 3), depth float32 (h, w) (z along the optical axis, 0 = sky / beyond max_dist),
        labels uint8 (h, w)."""
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)   # OpenCV centres
        R = T_world_cam[:3, :3].astype(np.float32)
        o = T_world_cam[:3, 3].astype(np.float32)
        d = dc.reshape(-1, 3) @ R.T                      # world ray directions with camera z = 1 (param = depth)
        n = d.shape[0]
        best = np.full(n, np.inf, np.float32)
        col = np.zeros((n, 3), np.float32)
        lab = np.zeros(n, np.uint8)
        shade = np.ones(n, np.float32)

        def take(tv, ok, colour, code=0, sh=None, idx=None):
            """tv / ok over the rays `idx` (all rays if None); colour(m) gets the mask of rays that win."""
            b = best if idx is None else best[idx]
            m = ok & (tv > 0.05) & (tv < b) & (tv < max_dist)
            if not m.any():
                return
            sel = m if idx is None else idx[m]
            best[sel] = tv[m]
            col[sel] = colour(m)
            lab[sel] = code
            shade[sel] = 1.0 if sh is None else (sh[m] if np.ndim(sh) else sh)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # road (z = 0) between the kerbs, sidewalks (z = 0.15) outside
            tz = -o[2] / d[:, 2]
            P = o + d * tz[:, None]
            road = np.abs(P[:, 1]) < 5.0

            def road_col(m):
                x, y = P[m, 0], P[m, 1]
                c = 70 + 22 * _hash2(np.floor(x / 0.35), np.floor(y / 0.35))[:, None] + np.zeros((1, 3))
                dash = (np.abs(y) < 0.09) & ((x % 6.0) < 3.0)
                edge = np.abs(np.abs(y) - 4.75) < 0.09
                c[dash | edge] = (225, 225, 210)
                return c
            take(tz, road, road_col)
            ts = (0.15 - o[2]) / d[:, 2]
            P2 = o + d * ts[:, None]
            side = (np.abs(P2[:, 1]) >= 5.0) & (np.abs(P2[:, 1]) < 9.0)

            def side_col(m):
                x, y = P2[m, 0], P2[m, 1]
                tile = ((np.floor(x / 1.2) + np.floor(y / 1.2)) % 2)[:, None]
                return 140 + 18 * tile + 14 * _hash2(np.floor(x / 0.6), np.floor(y / 0.6))[:, None]
            take(ts, side, side_col)
            for wy in (9.0, -9.0):                        # building fronts with windows
                ty = (wy - o[1]) / d[:, 1]
                P3 = o + d * ty[:, None]
                ok = (P3[:, 2] > 0.15) & (P3[:, 2] < 16.0)

                def wall_col(m, P3=P3, wy=wy):
                    x, z = P3[m, 0], P3[m, 2]
                    b = np.floor(x / 25.0)
                    hue = _hash2(b, np.full_like(b, 3 if wy > 0 else 7))
                    base = np.stack([150 + 70 * hue, 120 + 60 * _hash2(b, b + 1), 90 + 80 * (1 - hue)], 1)
                    u_, v_ = x % 3.0, z % 3.2
                    win = (u_ > 0.7) & (u_ < 2.3) & (v_ > 1.0) & (v_ < 2.6) & (z > 2.5)
                    base[win] = np.stack([50 + 30 * _hash2(np.floor(x / 3), np.floor(z / 3.2))] * 3, 1)[win] + \
                        np.array([0, 20, 45])
                    door = (z < 2.3) & ((x % 25.0) > 11) & ((x % 25.0) < 12.6)
                    base[door] = (60, 45, 35)
                    return base + 10 * _hash2(np.floor(x / 0.5), np.floor(z / 0.5))[:, None]
                take(ty, ok, wall_col, sh=0.92)
            # boxes: only those in front of the camera, and only the rays inside each one's projected rectangle
            Rcw = R.T
            for c, size, yaw, rgb, code in self.static_boxes(o[0] - 60.0, o[0] + 110.0) + self.dynamic_boxes(t):
                rect = self._rect(Rcw, o, K, w, h, c, size, yaw, max_dist)
                if rect is None:
                    continue
                r0, r1, c0, c1 = rect
                idx = (np.arange(r0, r1)[:, None] * w + np.arange(c0, c1)[None]).reshape(-1)
                self._box(o, d[idx], c, size, yaw, rgb, code, lambda tv, ok, colour, code=0, sh=None, idx=idx:
                          take(tv, ok, colour, code, sh, idx))
        hit = np.isfinite(best)
        z = np.where(hit, best, 0.0).astype(np.float32)
        yy = (v.reshape(-1) / h)
        col[~hit] = np.stack([110 + 90 * yy[~hit], 150 + 70 * yy[~hit], 210 + 25 * yy[~hit]], 1)
        col = col * shade[:, None]
        return (np.clip(col, 0, 255).astype(np.uint8).reshape(h, w, 3), z.reshape(h, w), lab.reshape(h, w))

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
        tmin = np.nanmax(tn, axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        ok = (tmax >= tmin) & (tmax > 0.05)
        if not ok.any():
            return
        face = np.argmax(np.nan_to_num(tn, nan=-np.inf), axis=1)    # axis of the entry face
        sh = np.where(face == 2, 1.08, np.where(face == 0, 0.86, 0.95)).astype(np.float32)
        base = np.asarray(rgb, np.float32)

        def colour(m):
            out = np.tile(base, (int(m.sum()), 1))
            if code in (CODE["car"], CODE["truck"]) or (code == 0 and H < 2.0 and L > 3.0):
                pz = (ob[2] + db[m, 2] * tmin[m]) / H + 0.5             # glass band on vehicles
                out[(pz > 0.62) & (pz < 0.9)] = (35, 45, 60)
            return out
        take(tmin, ok, colour, code, sh)


class SyntheticSource(Source):
    """One camera on the synthetic car: renders at `fps` in real time (frames carry ground-truth depth, labels
    and the true ego pose)."""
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

    def render_at(self, t):
        T_we = self.world.ego_pose(t)
        rgb, z, lab = self.world.render(T_we @ self.T_ego_cam, self.K, self.size[0], self.size[1], t)
        if self.depth_bias != 1.0 or self.depth_noise:
            z = z * self.depth_bias * (1 + self.depth_noise * self.rng.standard_normal(z.shape).astype(np.float32))
        return rgb, z.astype(np.float32), lab, T_we

    def _run(self):
        dt = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < nxt:
                time.sleep(nxt - now)
            t_cap = time.monotonic()
            rgb, z, lab, T_we = self.render_at(t_cap - self.world.t0)
            self._put(t=t_cap, rgb=rgb, depth=z, labels=lab, gt_pose=T_we)
            nxt = max(nxt + dt, time.monotonic() - dt)
