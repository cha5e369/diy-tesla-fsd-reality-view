"""Live ego motion from one camera and its metric depth, cheap enough for a Jetson's ARM cores:

RGBDOdometry  features tracked frame to frame with pyramidal Lucas-Kanade (forward-backward checked), lifted to 3D
              with the previous frame's depth, then PnP + RANSAC + Levenberg-Marquardt refinement. A constant-
              velocity prediction seeds both the optical flow (large flow at speed) and the PnP; points on moving
              objects (segmentation mask) are never used; a car standing still is detected (sub-pixel flow) and
              held exactly still, so the map does not drift at a red light.
RoadPlane     the road under the camera, fitted every frame (vectorised RANSAC on the lower image + SVD): camera
              height and tilt.
ScaleKeeper   monocular metric depth wanders in scale from frame to frame (and is biased for a camera it was not
              trained on); the camera's height above the road does not. Depth is rescaled by known_height /
              measured_height, smoothed. With the real mounting height (--cam-height) the map is metric.
"""
import math

import cv2
import numpy as np

from rv.geom import inv_T, make_T


def T_from_rt(rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    return make_T(R, np.asarray(tvec, np.float64).reshape(3))


def rt_from_T(T):
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return rvec.reshape(3, 1), T[:3, 3].reshape(3, 1).copy()


def scale_motion(T_rel, k):
    """The same motion k times as long (rotation angle and translation scaled): constant-velocity extrapolation."""
    r, t = rt_from_T(T_rel)
    return T_from_rt(r * k, t * k)


def interp_pose(T_a, T_b, s):
    """Pose s of the way from T_a to T_b (s may be < 0 or > 1: extrapolation)."""
    return T_a @ scale_motion(inv_T(T_a) @ T_b, s)


def unproject(pts, depth, K, bilinear=True, edge_rel=0.05):
    """pts (N, 2) pixel coords (OpenCV: pixel centres on integers) -> (N, 3) camera points and (N,) depth
    (0 = invalid). Bilinear depth where the four neighbours agree (on the road the depth changes by ~0.4 m per
    image row at 10 m: the nearest pixel would add that much noise), the nearest one across depth edges."""
    h, w = depth.shape
    u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    if bilinear:
        u0 = np.clip(np.floor(u).astype(np.int32), 0, w - 2)
        v0 = np.clip(np.floor(v).astype(np.int32), 0, h - 2)
        fu, fv = np.clip(u - u0, 0, 1), np.clip(v - v0, 0, 1)
        q = np.stack([depth[v0, u0], depth[v0, u0 + 1], depth[v0 + 1, u0], depth[v0 + 1, u0 + 1]], 1).astype(np.float64)
        d = (q[:, 0] * (1 - fu) * (1 - fv) + q[:, 1] * fu * (1 - fv) + q[:, 2] * (1 - fu) * fv + q[:, 3] * fu * fv)
        lo, hi = q.min(1), q.max(1)
        edge = (lo <= 0) | (hi - lo > edge_rel * np.maximum(hi, 1e-3))
        if edge.any():
            ui = np.clip(np.round(u[edge]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.round(v[edge]).astype(np.int32), 0, h - 1)
            d[edge] = depth[vi, ui]
    else:
        d = depth[np.clip(np.round(v).astype(np.int32), 0, h - 1), np.clip(np.round(u).astype(np.int32), 0, w - 1)]
        d = d.astype(np.float64)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)
    return X, d


class RGBDOdometry:
    """Keyframe RGB-D odometry. Features get their 3D position ONCE, from the keyframe's depth; every later frame
    tracks them on (KLT from the previous frame) and solves its pose against those same 3D points, so the error
    does not pile up frame after frame - only once per keyframe. A new keyframe is taken when too few features
    survive or the camera has moved / turned far enough."""
    LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def __init__(self, K, max_feats=600, min_feats=120, min_dist=10, min_depth=1.0, max_depth=35.0, reproj=1.5,
                 fb_thresh=0.8, hood=0.0, max_speed=70.0, still_px=0.25, kf_dist=8.0, kf_angle=10.0, kf_keep=0.45):
        self.K = np.asarray(K, np.float64)
        self.max_feats, self.min_feats, self.min_dist = max_feats, min_feats, min_dist
        self.min_depth, self.max_depth, self.reproj, self.fb = min_depth, max_depth, reproj, fb_thresh
        self.hood, self.max_speed, self.still_px = hood, max_speed, still_px
        self.kf_dist, self.kf_angle, self.kf_keep = kf_dist, math.radians(kf_angle), kf_keep
        self.orb = cv2.ORB_create(1500, scaleFactor=1.2, nlevels=6, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    def reset(self):
        self.prev = None                       # (gray, t, depth, dyn)
        self.T = np.eye(4)                     # T_c0_c: the current camera in the first camera's frame
        self.kf = None                         # keyframe: T_c0_kf, 3D points (N, 3) in its camera frame, count
        self.pts = np.zeros((0, 2), np.float32)    # the keyframe features' positions in the previous frame
        self.X = np.zeros((0, 3))                  # their 3D positions in the keyframe camera
        self.T_cur_kf = np.eye(4)
        self.rel = None                        # last motion between frames (prev cam -> cur cam) and its dt
        self.n_lost = 0

    def _predict(self, dt):
        if self.rel is None:
            return None
        T_rel, dt0 = self.rel
        return scale_motion(T_rel, dt / max(dt0, 1e-3))

    def _keyframe(self, gray, depth, dyn, keep_pts=None, keep_X_cur=None):
        """Make the current frame the keyframe: keep the surviving features (their 3D re-read from THIS depth)
        and add new ones."""
        h, w = gray.shape
        pts = keep_pts if keep_pts is not None else np.zeros((0, 2), np.float32)
        mask = ((depth > self.min_depth) & (depth < self.max_depth)).astype(np.uint8) * 255
        if dyn is not None:
            mask[dyn > 0] = 0
        if self.hood > 0:
            mask[int(h * (1 - self.hood)):] = 0
        for p in pts:
            cv2.circle(mask, (int(p[0]), int(p[1])), self.min_dist, 0, -1)
        need = self.max_feats - len(pts)
        if need > 0:
            new = cv2.goodFeaturesToTrack(gray, maxCorners=need, qualityLevel=0.008, minDistance=self.min_dist,
                                          mask=mask, blockSize=5)
            if new is not None:
                pts = np.concatenate([pts, new.reshape(-1, 2).astype(np.float32)])
        X, d = unproject(pts, depth, self.K)
        ok = (d > self.min_depth) & (d < self.max_depth)
        self.pts, self.X = pts[ok].astype(np.float32), X[ok]
        self.kf = (self.T.copy(), len(self.pts))
        self.T_cur_kf = np.eye(4)

    def track(self, gray, depth, t, dyn=None):
        """gray uint8 (h, w), depth metres (h, w) (0 = invalid), t seconds, dyn bool/uint8 (h, w) moving things.
        Returns (T_c0_c, info)."""
        if self.prev is None or self.kf is None:
            self.prev = (gray, t, depth, dyn)
            self._keyframe(gray, depth, dyn)
            return self.T.copy(), {"status": "init", "feats": len(self.pts), "inliers": 0}
        pg, pt, pdepth, pdyn = self.prev
        dt = max(t - pt, 1e-3)
        pred = self._predict(dt)                                       # prev cam -> cur cam
        info = {"status": "ok", "feats": int(len(self.pts)), "inliers": 0}
        T_pred_cur_kf = (pred @ self.T_cur_kf) if pred is not None else self.T_cur_kf
        new_T_cur_kf, keep = None, None
        if len(self.pts) >= 12:
            p0 = self.pts
            Xg = self.X @ T_pred_cur_kf[:3, :3].T + T_pred_cur_kf[:3, 3]      # where the prediction puts them
            guess = p0.copy()
            okp = Xg[:, 2] > 0.5
            guess[okp] = (Xg[okp, :2] / Xg[okp, 2:3]) * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]
            p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, gray, p0.reshape(-1, 1, 2), guess.reshape(-1, 1, 2).astype(np.float32),
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.LK)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, pg, p1, p0.reshape(-1, 1, 2).copy(),
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.LK)
            p1, pb = p1.reshape(-1, 2), pb.reshape(-1, 2)
            h, w = gray.shape
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb - p0, axis=1) < self.fb) & \
                (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
            if dyn is not None:
                good &= ~(dyn[np.clip(p1[:, 1].astype(int), 0, h - 1), np.clip(p1[:, 0].astype(int), 0, w - 1)] > 0)
            info["tracked"] = int(good.sum())
            if good.sum() >= 12:
                X, q = self.X[good], p1[good].astype(np.float64)
                rv, tv = rt_from_T(T_pred_cur_kf)
                ok, rv, tv, inl = cv2.solvePnPRansac(X, q, self.K, None, rv, tv, useExtrinsicGuess=True,
                                                     iterationsCount=100, reprojectionError=self.reproj,
                                                     confidence=0.995, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok or inl is None or len(inl) < 10:                     # bad prediction: solve from scratch
                    ok, rv, tv, inl = cv2.solvePnPRansac(X, q, self.K, None, iterationsCount=150,
                                                         reprojectionError=self.reproj, confidence=0.995,
                                                         flags=cv2.SOLVEPNP_EPNP)
                if ok and inl is not None and len(inl) >= 10:
                    idx = inl[:, 0]
                    rv, tv = cv2.solvePnPRefineLM(X[idx], q[idx], self.K, None, rv, tv)
                    cand = T_from_rt(rv, tv)
                    step = cand @ inv_T(self.T_cur_kf)                           # prev cam -> cur cam
                    if np.linalg.norm(step[:3, 3]) <= self.max_speed * dt + 0.3 and \
                            np.linalg.norm(rt_from_T(step)[0]) < 0.5 and self._plausible(step, pred, dt):
                        new_T_cur_kf = cand
                        info["inliers"] = int(len(idx))
                        sel = np.nonzero(good)[0][idx]
                        keep = sel
                        flow = np.linalg.norm(p1[sel] - p0[sel], axis=1)
                        if np.median(flow) < self.still_px and np.linalg.norm(step[:3, 3]) < 0.05:
                            new_T_cur_kf = self.T_cur_kf                         # standing still: hold the pose
                            info["status"] = "still"
                        self.pts, self.X = p1[sel].astype(np.float32), self.X[sel]
        # optical flow assumes small motion: at start-up (no speed known yet), after a failure, or with weak support
        # (a big jump between frames latching onto repeated texture - windows, lane dashes), match ORB descriptors
        # against the previous frame instead and keep whichever solution more features agree with
        tracked = info.get("tracked", 0)
        weak = new_T_cur_kf is None or (pred is None and info["inliers"] < 40) or info["inliers"] < 0.3 * tracked
        if weak:
            alt = self._orb_step(pg, pdepth, pdyn, gray, dyn, pred)
            if alt is not None and alt[1] > info["inliers"] * 1.2 + 5 and self._plausible(alt[0], pred, dt):
                new_T_cur_kf = alt[0] @ self.T_cur_kf                   # prev->cur, then keyframe->prev
                info.update(status="orb", inliers=alt[1])
                keep = None
                self.pts = np.zeros((0, 2), np.float32)                 # features restart at a fresh keyframe
        if new_T_cur_kf is None:
            self.n_lost += 1
            info["status"] = "coast"
            new_T_cur_kf = T_pred_cur_kf
        else:
            self.n_lost = 0
        step = new_T_cur_kf @ inv_T(self.T_cur_kf)
        self.T_cur_kf = new_T_cur_kf
        self.T = self.kf[0] @ inv_T(self.T_cur_kf)
        if info["status"] != "coast":
            self.rel = (step, dt)
        self.prev = (gray, t, depth, dyn)
        # new keyframe: features running out, or moved / turned far from the keyframe, or lost
        r, tr = rt_from_T(self.T_cur_kf)
        if (info["status"] in ("coast", "orb") or len(self.pts) < max(self.min_feats, self.kf_keep * self.kf[1])
                or np.linalg.norm(tr) > self.kf_dist or np.linalg.norm(r) > self.kf_angle):
            self._keyframe(gray, depth, dyn, keep_pts=self.pts if keep is not None else None)
            info["keyframe"] = True
        info["feats_after"] = int(len(self.pts))
        return self.T.copy(), info

    def _plausible(self, step, pred, dt, max_dv=8.0):
        """A car cannot change its velocity by more than ~max_dv m/s between two frames: a solution that would is
        a false match (repeated texture shifted by one period), not motion."""
        if pred is None:
            return True
        return np.linalg.norm(step[:3, 3] - pred[:3, 3]) <= max_dv * dt + 0.15

    def _orb_step(self, pg, pdepth, pdyn, gray, dyn, pred):
        """Previous frame -> current frame from ORB matches (3D from the previous depth, PnP + RANSAC).
        -> (T_cur_prev, inliers) or None."""
        def feats(img, m):
            mask = None if m is None else ((m == 0).astype(np.uint8) * 255)
            return self.orb.detectAndCompute(img, mask)
        k0, d0 = feats(pg, pdyn)
        k1, d1 = feats(gray, dyn)
        if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
            return None
        pairs = [m for m in self.bf.knnMatch(d0, d1, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(pairs) < 20:
            return None
        p0 = np.float32([k0[m[0].queryIdx].pt for m in pairs])
        p1 = np.float64([k1[m[0].trainIdx].pt for m in pairs])
        X, d = unproject(p0, pdepth, self.K)
        ok = (d > self.min_depth) & (d < self.max_depth)
        if ok.sum() < 15:
            return None
        ok_, rv, tv, inl = cv2.solvePnPRansac(X[ok], p1[ok], self.K, None, iterationsCount=200,
                                              reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok_ or inl is None or len(inl) < 15:
            return None
        rv, tv = cv2.solvePnPRefineLM(X[ok][inl[:, 0]], p1[ok][inl[:, 0]], self.K, None, rv, tv)
        T = T_from_rt(rv, tv)
        if np.linalg.norm(T[:3, 3]) > 8.0:
            return None
        return T, int(len(inl))


class RoadPlane:
    """The road plane in camera coordinates: unit normal n (pointing up, i.e. towards camera -y) and the camera's
    height h above it, from the lower part of a depth map."""

    def __init__(self, K, rows_from=0.5, cols=(0.22, 0.78), max_d=25.0, samples=2500, iters=64, thresh=0.07, seed=0):
        """rows_from / cols: the image band searched (the road ahead, not the kerbs and sidewalks at the sides)."""
        self.K = np.asarray(K, np.float64)
        self.rows_from, self.cols, self.max_d = rows_from, cols, max_d
        self.samples, self.iters, self.thresh = samples, iters, thresh
        self.rng = np.random.default_rng(seed)
        self.last = None

    def fit(self, depth, dyn=None):
        h, w = depth.shape
        r0 = int(h * self.rows_from)
        v, u = np.mgrid[r0:h:2, int(w * self.cols[0]):int(w * self.cols[1]):2]
        z = depth[v, u].astype(np.float64)
        ok = (z > 1.5) & (z < self.max_d)
        if dyn is not None:
            ok &= ~(dyn[v, u] > 0)
        u, v, z = u[ok], v[ok], z[ok]
        if len(z) < 200:
            return None
        if len(z) > self.samples:
            pick = self.rng.choice(len(z), self.samples, replace=False)
            u, v, z = u[pick], v[pick], z[pick]
        P = np.stack([(u - self.K[0, 2]) / self.K[0, 0] * z, (v - self.K[1, 2]) / self.K[1, 1] * z, z], 1)
        tri = P[self.rng.integers(0, len(P), (self.iters, 3))]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn = np.linalg.norm(n, axis=1)
        good = nn > 1e-6
        n[good] /= nn[good, None]
        n[n[:, 1] > 0] *= -1                                        # up = camera -y
        good &= n[:, 1] < -0.8                                      # roughly level: a road, not a wall
        if not good.any():
            return None
        n, tri = n[good], tri[good]
        d = -(n * tri[:, 0]).sum(1)
        score = (np.abs(P @ n.T + d) < self.thresh).sum(0)
        b = int(np.argmax(score))
        inl = P[np.abs(P @ n[b] + d[b]) < self.thresh]
        if len(inl) < 80:
            return None
        c = inl.mean(0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        nrm = vt[2] if vt[2][1] < 0 else -vt[2]
        hgt = float(-nrm @ c)                                       # camera (origin) height above the plane
        if not (0.3 < hgt < 4.0):
            return None
        self.last = (nrm, hgt, len(inl) / len(P))
        return self.last


def T_cam_ego_from_plane(n, h, rear_axle_back=1.9):
    """Ego frame from the road plane under a forward camera: z up (the plane normal), x forward (the optical axis
    projected on the road), origin on the road below the rear axle (rear_axle_back metres behind the camera).
    Returns T_cam_ego (ego -> camera)."""
    z_e = np.asarray(n, np.float64) / np.linalg.norm(n)
    x_e = np.array([0, 0, 1.0]) - z_e * z_e[2]
    x_e /= np.linalg.norm(x_e)
    y_e = np.cross(z_e, x_e)
    origin = -z_e * h - x_e * rear_axle_back
    return make_T(np.stack([x_e, y_e, z_e], 1), origin)


class ScaleKeeper:
    """Depth scale from the camera height: s = reference / measured, smoothed in log space and clamped.
    reference = the real mounting height if known; otherwise the median of the first `warmup` measurements (the
    scale then stays the network's average, but stops wandering)."""

    def __init__(self, cam_height=None, warmup=12, alpha=0.12, lo=0.5, hi=2.0):
        self.ref = cam_height
        self.warm = []
        self.warmup, self.alpha, self.lo, self.hi = warmup, alpha, lo, hi
        self.log_s = 0.0
        self.n = 0

    @property
    def s(self):
        return math.exp(self.log_s)

    def update(self, h_meas):
        if h_meas is None or not (0.3 < h_meas < 4.0):
            return self.s
        if self.ref is None:
            self.warm.append(h_meas)
            if len(self.warm) < self.warmup:
                return self.s
            self.ref = float(np.median(self.warm))
        raw = math.log(min(max(self.ref / h_meas, self.lo), self.hi))
        self.log_s = raw if self.n == 0 else self.log_s + self.alpha * (raw - self.log_s)
        self.n += 1
        return self.s


class Leveler:
    """Keeps pitch and roll from drifting: each frame the road normal measured under the car (RoadPlane, in the
    camera, through the mount into the world) should point straight up; a fraction `alpha` of the remaining tilt
    is taken out by rotating the world about the car's CURRENT position, so nothing jumps and the odometry's later
    motion comes out corrected too (an offset O applied to every odometry pose). Yaw is left alone: the road says
    nothing about it. On a long slope the map is levelled to the local road, which is what the view wants."""

    def __init__(self, alpha=0.08, max_tilt_deg=12.0):
        self.alpha, self.max_tilt = alpha, math.radians(max_tilt_deg)
        self.O = np.eye(4)

    def reset(self):
        self.O = np.eye(4)

    def apply(self, T_we_vo, n_cam=None, R_ego_cam=None):
        """T_we_vo: odometry pose; n_cam: measured road normal (camera coords) or None. -> levelled T_world_ego."""
        T = self.O @ T_we_vo
        if n_cam is None or self.alpha <= 0:
            return T
        n_w = T[:3, :3] @ (R_ego_cam @ np.asarray(n_cam, np.float64))
        n_w /= np.linalg.norm(n_w)
        axis = np.cross(n_w, [0.0, 0.0, 1.0])
        s = np.linalg.norm(axis)
        ang = math.atan2(s, n_w[2])
        if s < 1e-9 or ang > self.max_tilt:                   # level already, or a bad fit (a wall, a ramp)
            return T
        R, _ = cv2.Rodrigues(axis / s * ang * self.alpha)
        p = T[:3, 3]
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = p - R @ p                                  # rotate about the car's position
        self.O = M @ self.O
        return M @ T


class GroundAnchor:
    """Keeps the car on the map's own road. Odometry drifts vertically (a small pitch error in each step's motion,
    integrated over the distance): the car rises or sinks against the road the map already holds, and new road is
    fused above or below the old. Each frame the road the main camera sees now (its road pixels, or the lower middle
    of the image without classes) is binned in cells and compared with the map's road height in the same cells; a
    fraction `gain` of the median difference (at most max_step m) moves the pose. Like the Leveler, the correction
    is kept as an offset for the following odometry poses. The map is levelled to the local road (Leveler), so on a
    slope this follows the map too.
    The map's road height comes from the scene's street grid when there is a scene (set_reference(), rebuilt a few
    times a second anyway), else from the voxel map itself, refreshed every `refresh` frames: no per-frame query of
    the whole map."""

    def __init__(self, cell=0.5, gain=0.5, max_step=0.06, radius=20.0, min_cells=15, refresh=5):
        self.cell, self.gain, self.max_step, self.radius, self.min_cells = cell, gain, max_step, radius, min_cells
        self.refresh, self.k = refresh, 0
        self.ref = None                       # (x0, y0, cell, z grid (H, W) with nan where unknown)
        self.ext = False
        self.last = 0.0

    def set_reference(self, x0, y0, cell, z):
        """The map's road height on a grid (row = y, col = x), e.g. the scene's street cells."""
        self.ref, self.ext = (float(x0), float(y0), float(cell), np.asarray(z, np.float32)), True

    def _own_reference(self, vmap, ego_xyz, road_classes):
        import torch
        r = vmap.region(ego_xyz[:2], self.radius)
        if r["xyz"].shape[0] == 0:
            return
        if road_classes is not None:
            m = torch.isin(r["sem"], torch.tensor(road_classes, dtype=r["sem"].dtype, device=r["sem"].device))
        else:
            m = (r["xyz"][:, 2] - float(ego_xyz[2])).abs() < 0.4
        p = r["xyz"][m].cpu().numpy()
        if len(p) < 50:
            return
        c = self.cell
        x0, y0 = float(ego_xyz[0]) - self.radius, float(ego_xyz[1]) - self.radius
        n = int(2 * self.radius / c) + 1
        ix, iy = ((p[:, 0] - x0) / c).astype(int), ((p[:, 1] - y0) / c).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        zs, cnt = np.zeros((n, n)), np.zeros((n, n))
        np.add.at(zs, (iy[ok], ix[ok]), p[ok, 2])
        np.add.at(cnt, (iy[ok], ix[ok]), 1)
        self.ref = (x0, y0, c, np.where(cnt > 0, zs / np.maximum(cnt, 1), np.nan).astype(np.float32))

    def measure(self, vmap, road_pts, ego_xyz, road_classes=None):
        """road_pts: (N, 3) world points of the road seen now (torch). -> height correction (m)."""
        self.k += 1
        if not self.ext and (self.ref is None or self.k % self.refresh == 0):
            self._own_reference(vmap, ego_xyz, road_classes)
        if self.ref is None or road_pts.shape[0] < 50:
            return 0.0
        x0, y0, c, zr = self.ref
        p = road_pts.cpu().numpy()
        ix, iy = np.floor((p[:, 0] - x0) / c).astype(int), np.floor((p[:, 1] - y0) / c).astype(int)
        H, W = zr.shape
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ix, iy, z = ix[ok], iy[ok], p[ok, 2]
        key = iy * W + ix
        uq, inv = np.unique(key, return_inverse=True)
        zf = np.bincount(inv, weights=z) / np.bincount(inv)
        zm = zr.ravel()[uq]
        good = np.isfinite(zm)
        if good.sum() < self.min_cells:
            return 0.0
        dz = float(np.clip(np.median(zm[good] - zf[good]), -self.max_step / self.gain, self.max_step / self.gain))
        self.last = dz * self.gain
        return self.last
