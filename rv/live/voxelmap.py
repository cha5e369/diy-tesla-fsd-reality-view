"""The live world model: a voxel map on the GPU, organised in chunks so it can be streamed piece by piece.

Every voxel keeps the weighted mean position and colour of the points that fell in it, a blending weight (the sum of
the observations' depth confidence, capped: near observations count more), an evidence count (frames that saw it
minus frames that saw through it: confirms it after two sightings, removes it when it reaches zero, at any
distance), the time it was last seen, and its semantic class (rv/live/semantics.py) with the class's support: a
weighted majority vote over the frames that saw it (Boyer-Moore, one class and one number per voxel): a frame's
vote for the same class adds its strength, a vote for another class subtracts it, and the class changes when the
support falls below zero. Support is capped, so a voxel that really changes (a road works sign put up) follows
within a few frames while single wrong frames, the common error of a per-frame network, do not flip it. A voxel key is chunk-major (chunk x/y/z in the high bits, the voxel inside the 64^3 chunk in
the low 18 bits), so the voxels of one chunk are contiguous in the sorted key array: a chunk is two binary searches.

Per frame (integrate):
  carve   voxels a camera now sees THROUGH (in front of the observed depth) lose weight: what moved away (a parked car
          that left, a ghost from a depth error) fades out instead of staying forever.
  fuse    the frame's points are averaged per voxel (one vote per voxel per frame, weighted by depth confidence),
          then blended into the map with a capped running weight: surfaces settle and still follow real changes.
  insert  voxels not in the map go to a small sorted "delta" table; it is merged into the main table now and then
          (amortised sort: per-frame work is O(frame points x log map size), not O(map size log map size)).
  prune   every half second: carved-out voxels, one-off outliers that were never confirmed, and everything beyond
          the radius around the car (kept in an archive when recording).
Each step reports the chunks it touched; their version numbers go up, and the streamer re-sends those chunks.

chunk_points() gives a chunk's voxels for the client: positions in millimetres inside the chunk (uint16), colours
(uint8) and classes (uint8), 10 bytes per point, optionally coarsened (LOD 1 = 2x the voxel size, LOD 2 = 4x, the
class by weighted majority) for chunks far from the car. region() hands the scene builder the voxels around the car.
"""

import threading
import time

import numpy as np
import torch

from .semantics import N_SEM

OFF = 1 << 20                  # voxel coordinates are offset by this: +-2^20 voxels (+-105 km at 0.1 m) fit
CB = 6                         # chunk = 2^6 = 64 voxels per side
LOW = 3 * CB                   # bits of the voxel-in-chunk part of a key
LMASK = (1 << CB) - 1


def voxel_keys(xyz, voxel):
    v = torch.floor(xyz / voxel).long() + OFF
    c, l_ = v >> CB, v & LMASK
    return (c[:, 0] << 48) | (c[:, 1] << 33) | (c[:, 2] << 18) | (l_[:, 0] << 12) | (l_[:, 1] << 6) | l_[:, 2]


def chunk_coords(cid):
    """chunk id (key >> 18) -> integer chunk coordinates (cx, cy, cz) (offset removed)."""
    cx, cy, cz = (cid >> 30) & 0x7FFF, (cid >> 15) & 0x7FFF, cid & 0x7FFF
    o = OFF >> CB
    return cx - o, cy - o, cz - o


def chunk_origin(cid, voxel):
    cx, cy, cz = chunk_coords(cid)
    s = voxel * (1 << CB)
    return np.array([cx * s, cy * s, cz * s], np.float64)


class _Table:
    """Struct of arrays sorted by key."""
    FIELDS = ("keys", "xyz", "rgb", "w", "n", "t", "sem", "sw")

    def __init__(self, dev):
        self.keys = torch.zeros(0, dtype=torch.long, device=dev)
        self.xyz = torch.zeros(0, 3, device=dev)
        self.rgb = torch.zeros(0, 3, device=dev)
        self.w = torch.zeros(0, device=dev)
        self.n = torch.zeros(0, device=dev)
        self.t = torch.zeros(0, device=dev)
        self.sem = torch.zeros(0, dtype=torch.uint8, device=dev)
        self.sw = torch.zeros(0, device=dev)

    def __len__(self):
        return self.keys.shape[0]

    def set(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def select(self, m):
        for k in self.FIELDS:
            setattr(self, k, getattr(self, k)[m])

    def append_sorted(self, **new):
        order = torch.argsort(torch.cat([self.keys, new["keys"]]))
        for k in self.FIELDS:
            setattr(self, k, torch.cat([getattr(self, k), new[k]])[order])

    def find(self, keys):
        """-> (hit mask over keys, row index for the hits)"""
        n = len(self)
        if n == 0:
            return torch.zeros(keys.shape[0], dtype=torch.bool, device=keys.device), keys.new_zeros(0)
        pos = torch.searchsorted(self.keys, keys).clamp(max=n - 1)
        hit = self.keys[pos] == keys
        return hit, pos[hit]

    def range(self, lo, hi):
        a = int(torch.searchsorted(self.keys, torch.tensor([lo], device=self.keys.device)))
        b = int(torch.searchsorted(self.keys, torch.tensor([hi], device=self.keys.device)))
        return a, b


class VoxelMap:
    def __init__(self, voxel=0.10, device="cuda", wmax=8.0, carve_w=1.0, carve_rel=0.08, carve_slack=0.3,
                 carve_range=30.0, radius=80.0, transient_age=2.5, n_confirm=2.0, n_max=12.0, prune_every=0.5,
                 merge_frac=0.15, record=False, sem_max=6.0):
        self.voxel = float(voxel)
        self.sem_max = float(sem_max)
        self.dev = torch.device(device)
        self.wmax, self.carve_w, self.carve_rel, self.carve_slack = wmax, carve_w, carve_rel, carve_slack
        self.carve_range, self.radius, self.transient_age = carve_range, radius, transient_age
        self.n_confirm, self.n_max, self.prune_every, self.merge_frac = n_confirm, n_max, prune_every, merge_frac
        self.main, self.delta = _Table(self.dev), _Table(self.dev)
        self.versions = {}                     # chunk id -> version (bumped whenever the chunk changes)
        self.lock = threading.RLock()
        self.record = record
        self.archive = []                      # pruned voxels (xyz, rgb, w) when recording
        self.last_prune = 0.0
        self.stats = {"carved": 0, "new": 0, "updated": 0, "pruned": 0, "merges": 0, "ms": 0.0}

    @property
    def chunk_size(self):
        return self.voxel * (1 << CB)

    def __len__(self):
        return len(self.main) + len(self.delta)

    def _touch(self, cids):
        for c in cids:
            self.versions[c] = self.versions.get(c, 0) + 1

    @torch.inference_mode()
    def integrate(self, xyz, rgb, conf, t_now, views=(), ego_xy=None, sem=None, sem_conf=None):
        """xyz (M, 3) world points, rgb (M, 3) uint8, conf (M,) 0..1 (depth confidence), views: [(T_cw (4, 4),
        K (3, 3), depth (H, W), cam position (3,))] torch tensors on the map's device, used for carving.
        sem (M,) uint8 semantic classes (0 = no vote: a camera without a fresh result), sem_conf (M,) 0..1.
        Returns the set of chunk ids that changed."""
        t0 = time.perf_counter()
        with self.lock:
            touched = []
            for T_cw, K, depth, cam in views:
                for tab in (self.main, self.delta):
                    touched.append(self._carve(tab, T_cw, K, depth, cam))
            if xyz.shape[0]:
                keys = voxel_keys(xyz, self.voxel)
                uniq, inv = torch.unique(keys, return_inverse=True)
                U = uniq.shape[0]
                cw = conf.float().clamp(1e-3, 1.0)
                W = torch.zeros(U, device=self.dev).index_add_(0, inv, cw)
                X = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, xyz * cw[:, None]) / W[:, None]
                C = torch.zeros(U, 3, device=self.dev).index_add_(0, inv, rgb.float() * cw[:, None]) / W[:, None]
                cnt = torch.zeros(U, device=self.dev).index_add_(0, inv, torch.ones_like(cw))
                vote = W / cnt                                         # one vote per voxel and frame, 0..1
                # evidence per sighting: 1 near, up to 2 far (confidence <= 0.4, ~20 m): far surfaces are sampled
                # too sparsely (one image row spans metres of road) to be hit twice in the same voxel
                ev = 1.0 + ((1.0 - vote) / 0.6).clamp(0, 1)
                SC, SV, SH = self._sem_votes(inv, U, cw, vote, sem, sem_conf)
                found = torch.zeros(U, dtype=torch.bool, device=self.dev)
                for tab in (self.main, self.delta):
                    hit, idx = tab.find(uniq)
                    if idx.numel() == 0:
                        continue
                    a = vote[hit]
                    w_old = tab.w[idx].clamp(min=0)
                    w_new = w_old + a
                    k = (a / w_new)[:, None]
                    tab.xyz[idx] = tab.xyz[idx] + (X[hit] - tab.xyz[idx]) * k
                    tab.rgb[idx] = tab.rgb[idx] + (C[hit] - tab.rgb[idx]) * k
                    tab.w[idx] = w_new.clamp(max=self.wmax)
                    tab.n[idx] = (tab.n[idx].clamp(min=0) + ev[hit]).clamp(max=self.n_max)
                    tab.t[idx] = t_now
                    if SH is not None:
                        m = SH[hit]
                        if bool(m.any()):
                            j, L, st = idx[m], SC[hit][m], SV[hit][m]
                            cur, sup = tab.sem[j], tab.sw[j]
                            nw = torch.where(cur == L, sup + st, sup - st)
                            flip = nw < 0
                            tab.sem[j] = torch.where(flip, L, cur)
                            tab.sw[j] = torch.where(flip, -nw, nw).clamp(max=self.sem_max)
                    found |= hit
                    self.stats["updated"] += int(idx.numel())
                new = ~found
                if new.any():
                    n_new = int(new.sum())
                    if SH is None:
                        s_new = torch.zeros(n_new, dtype=torch.uint8, device=self.dev)
                        w_new = torch.zeros(n_new, device=self.dev)
                    else:
                        s_new = torch.where(SH[new], SC[new], torch.zeros_like(SC[new]))
                        w_new = torch.where(SH[new], SV[new], torch.zeros_like(SV[new]))
                    self.delta.append_sorted(keys=uniq[new], xyz=X[new], rgb=C[new], w=vote[new], n=ev[new],
                                             t=torch.full((n_new,), float(t_now), device=self.dev), sem=s_new, sw=w_new)
                    self.stats["new"] += n_new
                touched.append(uniq >> LOW)
            if len(self.delta) > max(20000, self.merge_frac * len(self.main)):
                self._merge()
            if t_now - self.last_prune > self.prune_every:
                touched.append(self._prune(t_now, ego_xy))
                self.last_prune = t_now
            cids = set()
            for c in touched:
                if c is not None and c.numel():
                    cids.update(torch.unique(c).tolist())
            self._touch(cids)
        self.stats["ms"] = (time.perf_counter() - t0) * 1e3
        return cids

    def _sem_votes(self, inv, U, cw, vote, sem, sem_conf):
        """This frame's class per voxel: the class with the most (depth confidence x class confidence) among its
        points, and the vote's strength: the voxel's frame vote x the winning share x the mean class confidence.
        -> (class uint8 (U,), strength (U,), voted bool (U,)), or (None, None, None) without classes."""
        if sem is None:
            return None, None, None
        s = sem.long().clamp(0, N_SEM - 1)
        has = s > 0
        if not bool(has.any()):
            return None, None, None
        sc = sem_conf.float().clamp(0.0, 1.0) if sem_conf is not None else torch.ones_like(cw)
        iv, w8 = inv[has], (cw * sc)[has]
        hist = torch.zeros(U * N_SEM, device=self.dev).index_add_(0, iv * N_SEM + s[has], w8).view(U, N_SEM)
        tot = hist.sum(1)
        best_w, best_c = hist.max(1)
        n_has = torch.zeros(U, device=self.dev).index_add_(0, iv, torch.ones_like(w8))
        mean_c = torch.zeros(U, device=self.dev).index_add_(0, iv, sc[has]) / n_has.clamp(min=1.0)
        voted = tot > 0
        strength = vote * best_w / tot.clamp(min=1e-6) * mean_c
        return best_c.to(torch.uint8), torch.where(voted, strength, torch.zeros_like(strength)), voted

    def _carve(self, tab, T_cw, K, depth, cam):
        """Weight off the voxels this camera sees through. -> chunk ids of the carved voxels."""
        n = len(tab)
        if n == 0:
            return None
        d2 = ((tab.xyz - cam) ** 2).sum(1)
        idx = torch.nonzero((d2 < self.carve_range ** 2) & (tab.n > 0)).squeeze(1)
        if idx.numel() == 0:
            return None
        pc = tab.xyz[idx] @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = pc[:, 2]
        H, W = depth.shape
        zc = z.clamp(min=1e-3)
        u = (K[0, 0] * pc[:, 0] / zc + K[0, 2]).floor().long()
        v = (K[1, 1] * pc[:, 1] / zc + K[1, 2]).floor().long()
        inside = (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d_obs = depth[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        free = inside & (d_obs > 0) & (z < d_obs * (1 - self.carve_rel) - self.carve_slack)
        sel = idx[free]
        if sel.numel() == 0:
            return None
        tab.n[sel] -= self.carve_w
        self.stats["carved"] += int(sel.numel())
        return tab.keys[sel] >> LOW

    def _merge(self):
        if len(self.delta) == 0:
            return
        m, d = self.main, self.delta
        order = torch.argsort(torch.cat([m.keys, d.keys]))
        m.set(**{k: torch.cat([getattr(m, k), getattr(d, k)])[order] for k in _Table.FIELDS})
        self.delta = _Table(self.dev)
        self.stats["merges"] += 1

    def _prune(self, t_now, ego_xy):
        """Drop carved-out voxels, unconfirmed old ones and everything beyond the radius. -> touched chunk ids."""
        out = []
        for tab in (self.main, self.delta):
            if len(tab) == 0:
                continue
            gone = (tab.n <= 0) | ((tab.n < self.n_confirm) & (t_now - tab.t > self.transient_age))
            if ego_xy is not None:
                far = ((tab.xyz[:, :2] - ego_xy) ** 2).sum(1) > self.radius ** 2
                if self.record and far.any():
                    keep = far & ~gone & (tab.n >= self.n_confirm)
                    if keep.any():
                        self.archive.append((tab.xyz[keep].cpu().numpy(), tab.rgb[keep].round().byte().cpu().numpy(),
                                             tab.w[keep].cpu().numpy(), tab.sem[keep].cpu().numpy()))
                gone |= far
            if gone.any():
                out.append(tab.keys[gone] >> LOW)
                self.stats["pruned"] += int(gone.sum())
                tab.select(~gone)
        return torch.cat(out) if out else None

    @torch.inference_mode()
    def chunk_points(self, cid, lod=0, n_min=None, sem_min=0.3):
        """-> (positions uint16 (n, 3) in mm from the chunk origin, colours uint8 (n, 3), classes uint8 (n,)) as
        numpy, for the client. Only confirmed voxels (evidence >= n_min); a class only where its support is at least
        sem_min (else 0). lod > 0 averages 2^lod x 2^lod x 2^lod voxel blocks, the class by weighted majority."""
        n_min = self.n_confirm if n_min is None else n_min
        lo, hi = cid << LOW, (cid + 1) << LOW
        with self.lock:
            parts = []
            for tab in (self.main, self.delta):
                if len(tab) == 0:
                    continue
                a, b = tab.range(lo, hi)
                if b > a:
                    sl = slice(a, b)
                    m = tab.n[sl] >= n_min
                    sm = torch.where(tab.sw[sl][m] >= sem_min, tab.sem[sl][m], torch.zeros_like(tab.sem[sl][m]))
                    parts.append((tab.keys[sl][m], tab.xyz[sl][m], tab.rgb[sl][m], tab.w[sl][m], sm))
            if not parts:
                return np.zeros((0, 3), np.uint16), np.zeros((0, 3), np.uint8), np.zeros(0, np.uint8)
            k, xyz, rgb, w, sm = (torch.cat(p) for p in zip(*parts))
            if lod > 0 and k.numel():
                loc = k & ((1 << LOW) - 1)
                lx, ly, lz = (loc >> 12) & LMASK, (loc >> 6) & LMASK, loc & LMASK
                coarse = ((lx >> lod) << 12) | ((ly >> lod) << 6) | (lz >> lod)
                uq, inv = torch.unique(coarse, return_inverse=True)
                Wc = torch.zeros(uq.numel(), device=self.dev).index_add_(0, inv, w)
                xyz = torch.zeros(uq.numel(), 3, device=self.dev).index_add_(0, inv, xyz * w[:, None]) / Wc[:, None]
                rgb = torch.zeros(uq.numel(), 3, device=self.dev).index_add_(0, inv, rgb * w[:, None]) / Wc[:, None]
                hist = torch.zeros(uq.numel() * N_SEM, device=self.dev).index_add_(
                    0, inv * N_SEM + sm.long(), w * (sm > 0).float()).view(-1, N_SEM)
                sm = torch.where(hist.sum(1) > 0, hist.argmax(1), torch.zeros_like(uq)).to(torch.uint8)
            org = torch.tensor(chunk_origin(cid, self.voxel), dtype=torch.float32, device=self.dev)
            q = ((xyz - org) * 1000.0).round().clamp(0, 65535).to(torch.int32)
            return (q.cpu().numpy().astype(np.uint16), rgb.round().clamp(0, 255).byte().cpu().numpy(),
                    sm.cpu().numpy().astype(np.uint8))

    @torch.inference_mode()
    def region(self, center_xy, radius, n_min=None, sem_min=0.3):
        """Confirmed voxels within `radius` (in x, y) of center_xy, for the scene builder: dict of tensors on the
        map's device: xyz (N, 3), rgb (N, 3) float, sem (N,) uint8 (0 where the class has less support than
        sem_min), sw (N,) the class support, w (N,) the blending weight."""
        n_min = self.n_confirm if n_min is None else n_min
        c = torch.as_tensor(np.asarray(center_xy, np.float32), device=self.dev)
        out = {k: [] for k in ("xyz", "rgb", "sem", "sw", "w")}
        with self.lock:
            for tab in (self.main, self.delta):
                if len(tab) == 0:
                    continue
                m = (tab.n >= n_min) & (((tab.xyz[:, :2] - c) ** 2).sum(1) < radius ** 2)
                out["xyz"].append(tab.xyz[m])
                out["rgb"].append(tab.rgb[m])
                out["sem"].append(torch.where(tab.sw[m] >= sem_min, tab.sem[m], torch.zeros_like(tab.sem[m])))
                out["sw"].append(tab.sw[m])
                out["w"].append(tab.w[m])
        if not out["xyz"]:
            return {"xyz": torch.zeros(0, 3, device=self.dev), "rgb": torch.zeros(0, 3, device=self.dev),
                    "sem": torch.zeros(0, dtype=torch.uint8, device=self.dev), "sw": torch.zeros(0, device=self.dev),
                    "w": torch.zeros(0, device=self.dev)}
        return {k: torch.cat(v) for k, v in out.items()}

    def chunk_center(self, cid):
        return chunk_origin(cid, self.voxel) + self.chunk_size / 2

    @torch.inference_mode()
    def snapshot(self, n_min=None):
        """Every confirmed voxel (alive + archived) as numpy (xyz float32, rgb uint8, w float32, semantic class
        uint8): for --record."""
        n_min = self.n_confirm if n_min is None else n_min
        with self.lock:
            xs, cs, ws, ss = [], [], [], []
            for tab in (self.main, self.delta):
                m = tab.n >= n_min
                xs.append(tab.xyz[m].cpu().numpy())
                cs.append(tab.rgb[m].round().byte().cpu().numpy())
                ws.append(tab.w[m].cpu().numpy())
                ss.append(tab.sem[m].cpu().numpy())
            for x, c, w, sm in self.archive:
                xs.append(x)
                cs.append(c)
                ws.append(w)
                ss.append(sm)
        return (np.concatenate(xs).astype(np.float32), np.concatenate(cs).astype(np.uint8),
                np.concatenate(ws).astype(np.float32), np.concatenate(ss).astype(np.uint8))

    def reset(self):
        with self.lock:
            stale = list(self.versions)
            self.main, self.delta = _Table(self.dev), _Table(self.dev)
            self.archive = []
            self._touch(stale)                     # every client drops those chunks (now empty)


@torch.inference_mode()
def reduce_points(xyz, rgb, voxel, lab=None):
    """Average points per voxel (the moving objects of one frame). Labels: majority per voxel."""
    if xyz.shape[0] == 0:
        return xyz, rgb, lab
    keys = voxel_keys(xyz, voxel)
    uq, inv = torch.unique(keys, return_inverse=True)
    U = uq.numel()
    one = torch.ones(xyz.shape[0], device=xyz.device)
    cnt = torch.zeros(U, device=xyz.device).index_add_(0, inv, one)
    X = torch.zeros(U, 3, device=xyz.device).index_add_(0, inv, xyz) / cnt[:, None]
    C = torch.zeros(U, 3, device=xyz.device).index_add_(0, inv, rgb.float()) / cnt[:, None]
    L = None
    if lab is not None:
        votes = torch.zeros(U * 16, device=xyz.device).index_add_(0, inv * 16 + lab.long().clamp(0, 15), one)
        L = votes.view(U, 16).argmax(1).to(torch.uint8)
    return X, C.round().clamp(0, 255).byte(), L


__all__ = ["VoxelMap", "voxel_keys", "chunk_origin", "chunk_coords", "reduce_points", "CB", "LOW"]
