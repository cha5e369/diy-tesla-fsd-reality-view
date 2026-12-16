"""Coloured point memory in world space.

Every frame: (1) carve - memory points that the current cameras now see through (free space) or see again
are dropped, so moving cars do not leave ghost trails and the live view always wins; (2) insert the new
points; (3) voxel-dedupe, newest wins; (4) prune by distance from the ego car and by age.
Areas outside the current cameras' view keep their last colour: the "memory" the video talks about.
"""
import torch


def unproject(depth, K, stride=1, min_depth=0.8):
    """depth (h, w) tensor, 0 = invalid -> (N, 3) camera-frame points and (N,) flat pixel indices."""
    h, w = depth.shape
    vs = torch.arange(0, h, stride, device=depth.device)
    us = torch.arange(0, w, stride, device=depth.device)
    v, u = torch.meshgrid(vs, us, indexing="ij")
    d = depth[v, u]
    ok = d > min_depth
    u, v, d = u[ok].float(), v[ok].float(), d[ok]
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    return torch.stack([x, y, d], 1), (v.long() * w + u.long())


def transform(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


class PointMemory:
    def __init__(self, voxel=0.10, radius=75.0, max_age=12.0, device="cpu"):
        self.voxel, self.radius, self.max_age = voxel, radius, max_age
        self.dev = torch.device(device)
        self.xyz = torch.zeros(0, 3, device=self.dev)
        self.rgb = torch.zeros(0, 3, dtype=torch.uint8, device=self.dev)
        self.t = torch.zeros(0, device=self.dev)
        self.w = torch.zeros(0, device=self.dev)

    def __len__(self):
        return self.xyz.shape[0]

    def carve(self, views, tol=0.05, slack=0.25, keep_surface=False):
        """views: [(T_cam_world 4x4, K 3x3, depth (h, w) 0=invalid)] tensors on self.dev."""
        if len(self) == 0:
            return
        keep = torch.ones(len(self), dtype=torch.bool, device=self.dev)
        for T_cw, K, depth in views:
            h, w = depth.shape
            pc = transform(T_cw, self.xyz)
            z = pc[:, 2]
            front = z > 0.3
            zc = z.clamp(min=0.3)
            u = (K[0, 0] * pc[:, 0] / zc + K[0, 2]).round().long()
            v = (K[1, 1] * pc[:, 1] / zc + K[1, 2]).round().long()
            inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            idx = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1))
            d_obs = depth.reshape(-1)[idx]
            seen = inside & (d_obs > 0)
            # in front of the surface the camera sees now (gone) or on it (replaced by the new point)
            if keep_surface:       # fusion mode: only what the camera now sees through (free space) goes
                drop = seen & (z < d_obs * (1 - tol) - slack)
            else:
                drop = seen & (z < d_obs * (1 + tol) + slack)
            keep &= ~drop
        self._select(keep)

    def insert(self, xyz, rgb, t, w=None):
        n = xyz.shape[0]
        self.xyz = torch.cat([self.xyz, xyz])
        self.rgb = torch.cat([self.rgb, rgb])
        self.t = torch.cat([self.t, torch.full((n,), float(t), device=self.dev)])
        self.w = torch.cat([self.w, torch.ones(n, device=self.dev) if w is None else w])

    def _keys(self, xyz):
        k = torch.floor(xyz / self.voxel).long() + (1 << 20)
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    def _reduce(self, xyz, rgb, t, w):
        """Weighted mean per voxel. Returns xyz, rgb(uint8), t(max), w(sum)."""
        uniq, inv = torch.unique(self._keys(xyz), return_inverse=True)
        U = uniq.shape[0]
        W = torch.zeros(U, device=self.dev).index_add_(0, inv, w)
        X = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, xyz * w[:, None])
        C = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, rgb.float() * w[:, None])
        T = torch.full((U,), -1e9, device=self.dev).scatter_reduce(0, inv, t, reduce="amax", include_self=True)
        return X / W[:, None], (C / W[:, None]).round().clamp(0, 255).to(torch.uint8), T, W

    def reduce_labelled(self, xyz, rgb, lab, n_lab=16):
        """Like _reduce with weight 1 per point, plus a uint8 label per point (e.g. a YOLO class code): each voxel
        keeps its most frequent label. Returns xyz, rgb(uint8), lab(uint8), in the same voxel order as _reduce."""
        uniq, inv = torch.unique(self._keys(xyz), return_inverse=True)
        U = uniq.shape[0]
        ones = torch.ones(xyz.shape[0], device=self.dev)
        W = torch.zeros(U, device=self.dev).index_add_(0, inv, ones)
        X = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, xyz)
        C = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, rgb.float())
        votes = torch.zeros(U * n_lab, device=self.dev).index_add_(0, inv * n_lab + lab.long().clamp(0, n_lab - 1), ones)
        L = votes.view(U, n_lab).argmax(1).to(torch.uint8)
        return X / W[:, None], (C / W[:, None]).round().clamp(0, 255).to(torch.uint8), L

    def fuse_insert(self, xyz, rgb, t, wmax=8.0):
        """Average the new frame per voxel (one vote per voxel per frame), then blend it into the memory with a
        running weight capped at wmax: surfaces settle instead of jittering, and still follow real changes."""
        if xyz.shape[0] == 0:
            return
        nx, nc, nt, _ = self._reduce(xyz, rgb, torch.full((xyz.shape[0],), float(t), device=self.dev),
                                     torch.ones(xyz.shape[0], device=self.dev))
        allx = torch.cat([self.xyz, nx])
        allc = torch.cat([self.rgb, nc])
        allt = torch.cat([self.t, nt])
        allw = torch.cat([self.w.clamp(max=wmax), torch.ones(nx.shape[0], device=self.dev)])
        self.xyz, self.rgb, self.t, self.w = self._reduce(allx, allc, allt, allw)

    def dedupe(self):
        if len(self) == 0:
            return
        k = torch.floor(self.xyz / self.voxel).long() + (1 << 20)
        key = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        uniq, inv = torch.unique(key, return_inverse=True)
        idx = torch.arange(len(self), device=self.dev)
        # rows are appended in time order, so the largest index in a voxel is its newest point
        win = torch.full((uniq.shape[0],), -1, dtype=torch.long, device=self.dev)
        win = win.scatter_reduce(0, inv, idx, reduce="amax", include_self=True)
        self._select(win)

    def prune(self, ego_xyz, now):
        d2 = ((self.xyz[:, :2] - ego_xyz[:2]) ** 2).sum(1)
        self._select((d2 < self.radius ** 2) & (now - self.t < self.max_age))

    def _select(self, m):
        self.xyz, self.rgb, self.t, self.w = self.xyz[m], self.rgb[m], self.t[m], self.w[m]
