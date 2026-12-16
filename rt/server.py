#!/usr/bin/env python3
"""Real-time Reality View streaming server.

Replays a recorded drive from scene bundles (run.py --bundle) while you orbit anywhere around the car: every frame
the GPU renders static Gaussians + moving objects + the car + the path ribbon from your camera, optionally runs the
1-step Difix clean-up, and streams JPEGs over a WebSocket. Open http://HOST:PORT/ in a browser.

  python rt/server.py --bundles /workspace/bundles --port 8800 [--difix-size 768x432] [--compile 1]
(run it with the Difix venv python when --difix is on).
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run as R  # noqa: E402  (sky_and_ground, grade, interp_pose)
from rv.geom import look_at  # noqa: E402
from rv.gs import GaussianRenderer  # noqa: E402
from rv.render import Splatter, car_points, ribbon_points  # noqa: E402

DEV = torch.device("cuda")
BLUE = torch.tensor([0.16, 0.52, 1.0])


class Scene:
    def __init__(self, bdir):
        with open(os.path.join(bdir, "timeline.json")) as f:
            tl = json.load(f)
        st = np.load(os.path.join(bdir, "static.npz"))
        self.name = os.path.basename(os.path.normpath(bdir))
        self.title = tl.get("title", self.name).replace("DIY Reality View | ", "")
        self.xyz = torch.from_numpy(st["xyz"]).to(DEV)
        self.rgb = torch.from_numpy(st["rgb"]).to(DEV)
        self.sigma = float(st["sigma"])
        self.trained = "scales" in st.files             # tools/train_gs.py map: anisotropic, own opacity
        if self.trained:
            from rv.carve import ego_corridor_keep            # spikes and floaters in our own lane go (as the export)
            ok = (st["scales"].max(1) <= 0.6) & ego_corridor_keep(st["xyz"], tl["frames"])
            if os.path.exists(os.path.join(bdir, "tracks.json")):       # and where the moving cars drove
                from rv.carve import traffic_swept_keep
                ok &= traffic_swept_keep(st["xyz"], json.load(open(os.path.join(bdir, "tracks.json"))))
            ok = torch.from_numpy(ok).to(DEV)
            self.xyz, self.rgb = self.xyz[ok], self.rgb[ok]
            self.scales = torch.from_numpy(st["scales"]).to(DEV)[ok]
            self.quats = torch.from_numpy(st["quats"]).to(DEV)[ok]
            self.opac = torch.from_numpy(st["opacity"]).to(DEV)[ok]
            self.col0 = self.rgb.float() / 255                  # colours the baker starts from / is pulled back to
            self.col = torch.nn.Parameter(self.col0.clone())     # baked by diffusion keyframes (Baker)
            self.bake_opt = None
        self.obj_sigma = float(tl.get("obj_sigma", 0.028))
        self.frames = tl["frames"]
        self.times = np.array([f["t"] for f in self.frames])
        self.T = [np.array(f["T_we"]) for f in self.frames]
        self.pos = np.array([T[:3, 3] for T in self.T])
        self.ground = [f["ground"] for f in self.frames]
        self.tracks = None
        if os.path.exists(os.path.join(bdir, "tracks.json")):    # tools/track_objects.py: vehicles as template models
            tr = json.load(open(os.path.join(bdir, "tracks.json")))
            self.tracks = ({t["id"]: t for t in tr["tracks"]}, tr["frames"])
        self.obj = []
        for f in self.frames:
            if f.get("objects"):
                src = f["objects"] if self.tracks is None else os.path.join("objects_rest", os.path.basename(f["objects"]))
                o = np.load(os.path.join(bdir, src))
                self.obj.append((torch.from_numpy(o["xyz"]).to(DEV), torch.from_numpy(o["rgb"]).to(DEV)))
            else:
                self.obj.append(None)
        self.front = [cv2.imread(os.path.join(bdir, f["front"]))[..., ::-1].copy() for f in self.frames]
        def small(im):                                       # the browser's camera inset: ~25 KB instead of ~300 KB
            s = 480 / max(im.shape[:2])
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
            return cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.front_jpg = [small(im) for im in self.front]
        # road colour: static points near the road around the first poses
        p0 = torch.tensor(self.pos[0], device=DEV, dtype=torch.float32)
        near = ((self.xyz[:, :2] - p0[:2]).norm(dim=1) < 12) & ((self.xyz[:, 2] - self.ground[0]).abs() < 0.15)
        self.road = (self.rgb[near].float().mean(0) / 255) if near.sum() > 100 else torch.tensor([0.42, 0.42, 0.44],
                                                                                               device=DEV)
        print(f"scene {self.name}: {len(self.xyz) / 1e6:.1f}M static, {len(self.frames)} frames, "
              f"{self.times[-1]:.1f}s", flush=True)

    @property
    def duration(self):
        return float(self.times[-1])

    def traffic_at(self, t, moving_only=False):
        """[(type, x, y, z, yaw, scale, stretch, colour)] of the vehicles at time t (poses interpolated)."""
        if self.tracks is None:
            return []
        info, frames = self.tracks
        i = int(np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 1))
        j = min(i + 1, len(self.times) - 1)
        s = 0.0 if j == i else float(np.clip((t - self.times[i]) / (self.times[j] - self.times[i]), 0, 1))
        B = {e[0]: e for e in frames[j]}
        out = []
        for e in frames[i]:
            if moving_only and info[e[0]]["static"]:
                continue
            f = B.get(e[0], e)
            dy = math.atan2(math.sin(f[4] - e[4]), math.cos(f[4] - e[4]))
            t_ = info[e[0]]
            out.append((t_["type"], e[1] + (f[1] - e[1]) * s, e[2] + (f[2] - e[2]) * s, e[3] + (f[3] - e[3]) * s,
                        e[4] + dy * s, t_["scale"], t_["stretch"], t_["color"]))
        return out

    def state_at(self, t):
        i = int(np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 1))
        j = min(i + 1, len(self.times) - 1)
        s = 0.0 if j == i else float(np.clip((t - self.times[i]) / (self.times[j] - self.times[i]), 0, 1))
        Ti = R.interp_pose(self.T[i], self.T[j] if j != i else None, s)
        g = (1 - s) * self.ground[i] + s * self.ground[j]
        return i, Ti, g


class Renderer:
    def __init__(self, W, H, fov=60.0, difix=None, car_mesh="", nf="", traffic_mesh=""):
        self.W, self.H = W, H
        self.traffic = None
        if traffic_mesh and os.path.exists(traffic_mesh):  # other vehicles as template meshes (tracks.json)
            from rv.carmesh import TrafficMeshes
            self.traffic = TrafficMeshes(traffic_mesh)
            print(f"traffic meshes: {sorted(self.traffic.t)}", flush=True)
        self.carmesh = None
        if car_mesh and os.path.exists(car_mesh):        # the browser viewer's GLB car as a shaded mesh
            from rv.carmesh import CarMesh
            self.carmesh = CarMesh(car_mesh)
            print(f"car mesh: {car_mesh} ({len(self.carmesh.I):,} triangles)", flush=True)
        self.spl = Splatter(W, H, fov, DEV)
        self.gs = GaussianRenderer(W, H, self.spl.f)
        P, C = car_points()
        self.car_P, self.car_C = torch.from_numpy(P).to(DEV), torch.from_numpy(C).to(DEV)
        self.difix = difix
        self.reproj = Reprojector(W, H, self.spl.f)
        self.tblend = TemporalBlend(self.reproj)
        self.nf = None
        if nf and os.path.exists(nf):                     # real-time neural fixer, every frame (rv/nf.py)
            from rv.nf import NeuralFixer
            self.nf = NeuralFixer(nf, Reprojector(768, 432, self.spl.f * 768 / W))
            print(f"neural fixer: {nf}", flush=True)

    @torch.inference_mode()
    def render(self, sc, t, az, el, dist, use_fix, path_s=4.0):
        i, Ti, g = sc.state_at(t)
        T_car = Ti.copy()
        T_car[:3, 3] = [Ti[0, 3], Ti[1, 3], g]
        car_w = R.transform(R.T32(T_car, DEV), self.car_P)
        tgt = np.array([Ti[0, 3], Ti[1, 3], g + 1.0])
        yaw = math.atan2(Ti[1, 0], Ti[0, 0]) + az
        eye = tgt + dist * np.array([math.cos(el) * math.cos(yaw), math.cos(el) * math.sin(yaw), math.sin(el)])
        T_cw = R.T32(look_at(eye, tgt), DEV)
        parts = [(sc.xyz, sc.col.detach(), sc.scales, sc.opac, sc.quats) if sc.trained else (sc.xyz, sc.rgb, sc.sigma, 0.92)]
        if sc.obj[i] is not None:
            parts.append((sc.obj[i][0], sc.obj[i][1], sc.obj_sigma, 0.95))
        ov = [] if self.carmesh else [(car_w, self.car_C, 0.022, 1.0)]  # ego car + path: over the fixed world
        fut = [k for k in range(i, len(sc.times)) if sc.times[k] - t < path_s]
        if len(fut) > 2:
            nose = (T_car @ np.array([3.7, 0, 0, 1]))[:3]
            ahead = [p for p in sc.pos[fut[1:]] if (np.linalg.inv(T_car) @ np.r_[p, 1])[0] > 3.7]
            RP, RA, RC = ribbon_points(np.concatenate([nose[None], np.array(ahead).reshape(-1, 3)]), g, step=0.06)
            if len(RP):
                col = (BLUE[None] * (1 - torch.from_numpy(RC)[:, None]) + torch.tensor([0.95, 0.97, 1.0]) *
                       torch.from_numpy(RC)[:, None])
                ov.append((torch.from_numpy(RP).to(DEV), (col * 255).byte().to(DEV), 0.035,
                           torch.from_numpy(RA).to(DEV).clamp(0, 1)))

        def splat(ps, **kw):
            xyz = torch.cat([p[0] for p in ps])
            rgb = torch.cat([p[1] if p[1].is_floating_point() else p[1].float() / 255 for p in ps])
            op = torch.cat([p[3] if torch.is_tensor(p[3]) else torch.full((len(p[0]),), p[3], device=DEV) for p in ps])
            if any(len(p) > 4 for p in ps):          # a trained map: anisotropic scales + rotations for every part
                sig = torch.cat([p[2] if torch.is_tensor(p[2]) else torch.full((len(p[0]), 3), p[2], device=DEV) for p in ps])
                q = torch.cat([p[4] if len(p) > 4 else torch.tensor([1.0, 0, 0, 0], device=DEV).expand(len(p[0]), 4)
                               for p in ps])
                return self.gs.render(T_cw, xyz, rgb, sig, opacity=op, quats=q, **kw)
            sig = torch.cat([torch.full((len(p[0]),), p[2], device=DEV) for p in ps])
            return self.gs.render(T_cw, xyz, rgb, sig, opacity=op, **kw)
        # whatever hangs between the camera and the car (traffic lights, signs, wires the chase camera passes close to)
        # fades out instead of filling the screen as a huge blur; the road at the bottom of the view is further away
        fade = (max(1.5, 0.3 * dist), max(4.0, 0.55 * dist))
        gc, ga, gz = splat(parts, near_fade=fade)
        dyn = torch.zeros(self.H, self.W, dtype=torch.bool, device=DEV)   # pixels of things that move (no history)
        if sc.obj[i] is not None:
            _, oa_o, _ = splat(parts[-1:], near_fade=fade)
            dyn |= oa_o[..., 0] > 0.3
        if ov:
            oc, oa, oz = splat(ov)
        else:
            oc, oa = torch.zeros(self.H, self.W, 3, device=DEV), torch.zeros(self.H, self.W, 1, device=DEV)
            oz = torch.full((self.H, self.W), float("inf"), device=DEV)
        if self.carmesh is not None:                      # mesh car and splatted path, nearer one on top
            cc, ca, cz = self.carmesh.render(T_cw, R.T32(T_car, DEV), self.spl.f, self.W, self.H)
            front = (cz <= oz)[..., None]
            oc, oa = (torch.where(front, cc + (1 - ca) * oc, oc + (1 - oa) * cc),
                      torch.where(front, ca + (1 - ca) * oa, oa + (1 - oa) * ca))
            oz = torch.minimum(cz, oz)
        bg_c, bg_z = R.sky_and_ground(self.spl, T_cw, g, sc.road, R.T32(T_car[:2, 3], DEV), DEV)
        bg = bg_c.view(self.H, self.W, 3)
        tv = sc.traffic_at(t, moving_only=True) if self.traffic is not None else []
        if self.traffic is not None and sc.tracks is not None and getattr(sc, "parked", None) is None:
            info, frames = sc.tracks                     # parked cars never move: their buffers are built once
            missing = sorted({t["type"] for t in info.values()} - set(self.traffic.t))
            if missing:                                  # e.g. bicycle / motorcycle in an older traffic_mesh.npz
                print(f"traffic mesh has no {missing}: those tracks are not drawn; re-extract it from a scene that "
                      f"has them (REPRODUCE.md, 'Rebuilding the car meshes')", flush=True)
            sc.parked = self.traffic.build([(info[e[0]]["type"], *e[1:5], info[e[0]]["scale"], info[e[0]]["stretch"],
                                             info[e[0]]["color"]) for e in frames[0] if info[e[0]]["static"]])
        if self.traffic is not None and (tv or (getattr(sc, "parked", None) is not None and len(sc.parked[0]))):
            mc, ma, mz = self.traffic.render(T_cw, tv, self.spl.f, self.W, self.H, static=sc.parked)
            if self.traffic.last_dyn is not None:
                dyn |= self.traffic.last_dyn & (mz < gz)
            front = (mz < gz)[..., None]
            img = torch.where(front, mc + (1 - ma) * (gc + (1 - ga) * bg), gc + (1 - ga) * (mc + (1 - ma) * bg))
            gz = torch.minimum(gz, torch.where(ma[..., 0] > 0.5, mz, torch.full_like(mz, float("inf"))))
        else:
            img = gc + (1 - ga) * bg
        z = torch.where(torch.isfinite(gz), gz, bg_z.view(self.H, self.W))
        fa = torch.where(torch.isfinite(z), torch.exp(-z.clamp(max=1e4) / 220.0), torch.ones_like(z))[..., None]
        img = img * fa + self.spl.fog_color * (1 - fa)
        img = R.grade(img.clamp(0, 1))
        ozf = torch.where(torch.isfinite(oz), oz, torch.zeros_like(oz))
        vis = ~(z < ozf - 0.5 - 0.05 * ozf)            # world clearly in front hides the car (path stays on the road)
        col = (oc / oa.clamp(min=1e-4)).clamp(0, 1)
        oa = oa * vis[..., None].float()
        oc = R.grade(col) * oa
        self.last_dyn = torch.nn.functional.max_pool2d(dyn.float()[None, None], 5, 1, 2)[0, 0] > 0
        return img, i, z, T_cw, (oc, oa)


class Reprojector:
    """Warp the latest diffusion keyframe (image + depth + camera) into the current view using the current render's
    depth; pixels whose depth disagrees (newly revealed) or fall outside keep the raw render."""

    def __init__(self, W, H, f):
        v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
                              torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")
        self.ray = torch.stack([(u - W / 2) / f, (v - H / 2) / f, torch.ones_like(u)], -1)     # (H, W, 3), z = 1
        self.W, self.H, self.f = W, H, f

    def __call__(self, raw, z, T_cw, key, dyn=None):
        warped, okf, cover = self.warp(key, z, T_cw, cur_dyn=dyn)
        return warped * okf + raw * (1 - okf), cover

    def warp(self, key, z, T_cw, mode="bilinear", cur_dyn=None):
        """key (image, depth, T_cw[, moving-object mask]) seen from another camera -> (image in this view, soft valid
        mask (H,W,1), cover). Pixels showing moving things, then or now, are never carried over (no ghost copies)."""
        kimg, kz, kT = key[:3]
        kdyn = key[3] if len(key) > 3 else None
        zc = torch.where(torch.isfinite(z), z, torch.full_like(z, 1e4)).clamp(max=1e4)
        pc = self.ray * zc[..., None]
        R, t = T_cw[:3, :3], T_cw[:3, 3]
        pw = (pc - t) @ R                                  # camera -> world (R orthonormal: R^T x)
        pk = pw @ kT[:3, :3].T + kT[:3, 3]
        zk = pk[..., 2].clamp(min=1e-3)
        uk = self.f * pk[..., 0] / zk + self.W / 2
        vk = self.f * pk[..., 1] / zk + self.H / 2
        grid = torch.stack([uk / (self.W - 1) * 2 - 1, vk / (self.H - 1) * 2 - 1], -1)[None]
        warped = torch.nn.functional.grid_sample(kimg.permute(2, 0, 1)[None], grid, mode=mode,
                                                 align_corners=True)[0].permute(1, 2, 0)
        kzc = torch.where(torch.isfinite(kz), kz, torch.full_like(kz, 1e4)).clamp(max=1e4)
        dk = torch.nn.functional.grid_sample(kzc[None, None], grid, mode="nearest", align_corners=True)[0, 0]
        inside = (grid.abs() <= 1).all(-1)[0] & (pk[..., 2] > 0.1)
        if kdyn is not None:
            inside &= torch.nn.functional.grid_sample(kdyn.float()[None, None], grid, mode="nearest",
                                                      align_corners=True)[0, 0] < 0.5
        if cur_dyn is not None:
            inside &= ~cur_dyn
        ok = inside & ((dk - pk[..., 2]).abs() < 0.04 * pk[..., 2] + 0.25)
        okf = ok.float()[None, None]
        okf = -torch.nn.functional.max_pool2d(-okf, 5, 1, 2)                       # erode: soft seam
        okf = torch.nn.functional.avg_pool2d(okf, 5, 1, 2)[0, 0][..., None]
        return warped, okf, float(ok.float().mean())


class TemporalBlend:
    """Like TAA for the diffusion look: the last shown image is carried to the new view (depth reprojection) and moves a
    little towards the newest diffusion keyframe each frame (alpha), so keyframe changes fade in instead of popping.
    Where no keyframe covers it drifts slowly back to the raw render; where history is invalid (newly seen, moving
    things) it takes the target at once."""

    def __init__(self, reproj, alpha=0.1, alpha_raw=0.04):
        """alpha / alpha_raw are per 1/60 s; scaled to the real frame time (30 fps: alpha 0.19)."""
        self.rp, self.alpha, self.alpha_raw = reproj, alpha, alpha_raw
        self.hist, self.t_last = None, None

    def reset(self):
        self.hist, self.t_last = None, None

    def __call__(self, raw, z, T_cw, key, dyn=None, dt=None):
        now = time.time()
        if dt is not None:                                    # offline rendering: the video's frame time
            n60 = dt * 60
        else:
            n60 = min(max((now - self.t_last) * 60, 0.5), 6.0) if self.t_last is not None else 1.0
        self.t_last = now
        al, alr = 1 - (1 - self.alpha) ** n60, 1 - (1 - self.alpha_raw) ** n60
        tgt, a = raw, torch.full_like(raw[..., :1], alr)
        cover = 0.0
        if key is not None:
            kw, kok, cover = self.rp.warp(key, z, T_cw, cur_dyn=dyn)
            tgt = kw * kok + raw * (1 - kok)
            a = al * kok + alr * (1 - kok)
        if self.hist is not None:
            hw, hok, _ = self.rp.warp(self.hist, z, T_cw, mode="bicubic", cur_dyn=dyn)
            hw = hw.clamp(0, 1)
            out = hok * (hw + a * (tgt - hw)) + (1 - hok) * tgt
        else:
            out = tgt
        self.hist = (out, z, T_cw, dyn)
        return out, cover


class Baker:
    """Bakes diffusion keyframes into the trained map's splat colours: after each keyframe a few gradient steps pull
    the colours seen from that camera towards the fixed image (only where the static map is the visible, near surface),
    with a pull back to the trained colours. The plain render then looks more like the diffusion output everywhere."""

    def __init__(self, f_full, W_full, size=(640, 360), steps=2, lr=0.01, reg=0.2, max_depth=25.0):
        self.w, self.h = size
        self.f = f_full * self.w / W_full
        self.steps, self.lr, self.reg, self.max_depth = steps, lr, reg, max_depth
        self.n = 0

    def __call__(self, sc, target, z, T_cw):
        if not getattr(sc, "trained", False):
            return
        from gsplat import rasterization
        F_ = torch.nn.functional
        tgt = F_.interpolate(target.permute(2, 0, 1)[None], size=(self.h, self.w), mode="area")[0].permute(1, 2, 0)
        zs = F_.interpolate(torch.nan_to_num(z, posinf=1e4)[None, None], size=(self.h, self.w), mode="nearest")[0, 0]
        K = torch.tensor([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1.0]], device=DEV)
        if sc.bake_opt is None:
            sc.bake_opt = torch.optim.Adam([sc.col], lr=self.lr)
        with torch.enable_grad():
            for _ in range(self.steps):
                out, alpha, _ = rasterization(sc.xyz, sc.quats, sc.scales, sc.opac, sc.col, T_cw[None], K[None],
                                              self.w, self.h, near_plane=0.3, far_plane=400.0, render_mode="RGB+ED",
                                              rasterize_mode="classic")
                col, ed, al = out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]
                m = (al > 0.95) & (ed < self.max_depth) & (ed < zs + 0.3)   # static map is what the camera sees there
                if int(m.sum()) < 500:
                    return
                loss = (col - tgt).abs().mean(-1)[m].mean() + self.reg * ((sc.col - sc.col0) ** 2).mean()
                sc.bake_opt.zero_grad(set_to_none=True)
                loss.backward()
                sc.bake_opt.step()
                with torch.no_grad():
                    sc.col.clamp_(0, 1)
        self.n += 1


class FixWorker:
    """Runs Difix on the newest frame in a background thread (own CUDA stream) and publishes keyframes."""

    def __init__(self, difix, baker=None, min_dt=0.2):
        import threading
        self.difix, self.req, self.key, self.ms = difix, None, None, 0.0
        self.min_dt = min_dt                                # at most 1/min_dt keyframes a second: leaves GPU to the render
        self.baker, self.bake = baker, baker is not None
        self.cv = threading.Condition()
        self.stream = torch.cuda.Stream()
        threading.Thread(target=self.loop, daemon=True).start()

    def submit(self, img, z, T_cw, ref, sc=None, dyn=None):
        ev = torch.cuda.Event()
        req = (img.clone(), z.clone(), T_cw.clone(), ref, sc, None if dyn is None else dyn.clone())
        ev.record()                                         # the worker's stream waits for these copies
        with self.cv:
            self.req = req + (ev,)
            self.cv.notify()

    def loop(self):
        while True:
            with self.cv:
                while self.req is None:
                    self.cv.wait()
                img, z, T, ref, sc, dyn, ev = self.req
                self.req = None
            t0 = time.time()
            self.stream.wait_event(ev)
            with torch.cuda.stream(self.stream), torch.inference_mode():
                out = self.difix(img, ref)
            self.stream.synchronize()
            self.ms = (time.time() - t0) * 1e3
            self.key = (out, z, T, dyn)
            rest = self.min_dt - (time.time() - t0)
            if rest > 0:
                time.sleep(rest)
            if self.bake and self.baker is not None and sc is not None:
                with torch.cuda.stream(self.stream):
                    self.baker(sc, out.clone(), z, T)
                self.stream.synchronize()


def encode_jpeg(img, q=85):
    u8 = (img.clamp(0, 1) * 255).byte()
    try:
        from torchvision.io import encode_jpeg as ej
        return ej(u8.permute(2, 0, 1).contiguous(), quality=q).cpu().numpy().tobytes()
    except Exception:
        ok, b = cv2.imencode(".jpg", u8.cpu().numpy()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        return b.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", default="/workspace/bundles")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--W", type=int, default=1280)
    ap.add_argument("--H", type=int, default=720)
    ap.add_argument("--difix", type=int, default=1)
    ap.add_argument("--difix-model", default="nvidia/difix_ref")
    ap.add_argument("--difix-size", default="768x432")
    ap.add_argument("--difix-weights", default="", help="fine-tuned UNet state dict (stage 2)")
    ap.add_argument("--car-mesh", default="/workspace/car_mesh.npz", help="ego car mesh from the viewer's GLB ('' = points)")
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--nf", default="/workspace/nf.pt", help="real-time neural fixer weights (tools/train_nf.py)")
    ap.add_argument("--key-dt", type=float, default=0.25, help="min seconds between diffusion keyframes (GPU for rendering)")
    ap.add_argument("--max-fps", type=float, default=30.0, help="stream frame rate cap")
    ap.add_argument("--bake", type=int, default=0, help="bake diffusion keyframes into the trained map's colours "
                    "(experimental: made held-out views worse, L1 to Difix 0.100 -> 0.111 after 300 keyframes)")
    ap.add_argument("--traffic-mesh", default="/workspace/traffic_mesh.npz", help="vehicle templates ('' = points)")
    a = ap.parse_args()
    from aiohttp import WSMsgType, web

    scenes = {}
    for d in sorted(os.listdir(a.bundles)):
        if os.path.exists(os.path.join(a.bundles, d, "timeline.json")):
            scenes[d] = Scene(os.path.join(a.bundles, d))
    difix = None
    if a.difix:
        from rv.difix import Difix
        w, h = (int(v) for v in a.difix_size.split("x"))
        # no temporal stabiliser here: keyframes come from moving views, so blending with the previous output smears
        difix = Difix(a.difix_model, (w, h), compile=bool(a.compile), lora=a.difix_weights or None, stabilize=0)
    rend = Renderer(a.W, a.H, difix=difix, car_mesh=a.car_mesh, nf=a.nf, traffic_mesh=a.traffic_mesh)
    for sc in scenes.values():                 # warm up (and compile)
        for _ in range(2):
            img, i, z, T, _ = rend.render(sc, 1.0, math.pi, math.radians(28), 14.0, False)
            if difix is not None:
                difix(img, sc.front[i])
    worker = FixWorker(difix, Baker(rend.spl.f, rend.W) if a.bake else None, min_dt=a.key_dt) if difix is not None else None
    if worker is not None:                     # the worker's first call on its own stream is slow: do it now
        t0 = time.time()
        for _ in range(3):
            worker.key = None
            worker.submit(img, z, T, sc.front[i])
            while worker.key is None:
                time.sleep(0.02)
        worker.key = None
        difix.reset()
        print(f"worker warm-up {time.time() - t0:.1f} s, last {worker.ms:.0f} ms", flush=True)
    print("ready", flush=True)
    lock = asyncio.Lock()
    html = open(os.path.join(ROOT, "rt", "client.html"), encoding="utf-8").read()

    async def index(_):
        return web.Response(text=html, content_type="text/html")

    async def front(req):
        sc = scenes.get(req.match_info["scene"])
        k = int(req.match_info["i"])
        if sc is None or not 0 <= k < len(sc.front_jpg):
            raise web.HTTPNotFound()
        return web.Response(body=sc.front_jpg[k], content_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    async def ws(req):
        sock = web.WebSocketResponse(max_msg_size=1 << 20)
        await sock.prepare(req)
        names = list(scenes)
        st = {"scene": names[0], "t": 0.0, "playing": True, "speed": 1.0, "az": math.pi, "el": math.radians(28),
              "dist": 14.0, "fix": difix is not None, "sync": False, "blend": True,
              "measure": False, "nf": False, "codec": "jpeg", "bake": bool(a.bake), "nffill": False}
        h264, sent_init = None, False
        prev = {}
        await sock.send_str(json.dumps({"type": "hello", "scenes": [{"name": n, "title": scenes[n].title,
                                                                      "duration": scenes[n].duration} for n in names],
                                        "difix": difix is not None, "nf": rend.nf is not None, "h264": True}))
        loop = asyncio.get_running_loop()
        alive = True

        async def reader():
            nonlocal alive
            async for msg in sock:
                if msg.type == WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if m.get("scene") in scenes and m["scene"] != st["scene"]:
                        st["t"] = 0.0
                        if difix is not None:
                            difix.reset()
                        rend.tblend.reset()
                        if rend.nf is not None:
                            rend.nf.reset()
                        if worker is not None:
                            worker.key = None
                    st.update({k: v for k, v in m.items() if k in st})
                    if isinstance(m.get("alpha"), (int, float)):        # temporal blend strength (tests / tuning)
                        rend.tblend.alpha = float(m["alpha"])
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
            alive = False

        rt = asyncio.create_task(reader())
        last, due = time.time(), None
        while alive and not sock.closed:
            now = time.time()
            sc = scenes[st["scene"]]
            if st["playing"]:
                st["t"] = (st["t"] + (now - last) * st["speed"]) % max(sc.duration, 1e-3)
            last = now
            t0 = time.time()
            if st["codec"] == "h264" and h264 is None:
                from h264 import H264Stream
                h264 = H264Stream(rend.W, rend.H)
                sent_init = False
            def step():
                img, i, z, T, (oc, oa) = rend.render(sc, st["t"], st["az"], st["el"], st["dist"], False)
                cover, nf_ms = 0.0, 0.0
                if st["fix"] and st["nf"] and rend.nf is not None and not st["sync"]:
                    t_nf = time.time()                     # neural fixer on every frame (temporally stable, ~2 ms)
                    img = rend.nf(img, z, T)
                    torch.cuda.synchronize()
                    nf_ms, cover = (time.time() - t_nf) * 1e3, 1.0
                    rend.tblend.reset()
                elif st["fix"] and worker is not None:
                    if rend.nf is not None and not st["nffill"]:
                        rend.nf.reset()
                    if st["sync"]:                         # diffusion on every frame (slow, exact)
                        img = difix(img, sc.front[i])
                        cover = 1.0
                    else:                                  # newest diffusion keyframe, faded in over the shown history
                        worker.bake = st["bake"]
                        dyn = rend.last_dyn
                        worker.submit(img, z, T, sc.front[i], sc, dyn)
                        if st["blend"]:
                            base = img
                            if st["nffill"] and rend.nf is not None:   # where no keyframe reaches: neural fix, not raw
                                base = rend.nf(img, z, T)
                            img, cover = rend.tblend(base, z, T, worker.key, dyn)
                        elif worker.key is not None:
                            img, cover = rend.reproj(img, z, T, worker.key, dyn)
                else:
                    rend.tblend.reset()
                werr = 0.0
                if st["measure"]:                          # temporal error: this frame vs the last one carried here
                    if prev.get("f") is not None:
                        pw, pok, _ = rend.reproj.warp(prev["f"], z, T)
                        pok = pok * (oa < 0.01).float()
                        werr = float(((img - pw).abs().mean(-1, keepdim=True) * pok).sum() / pok.sum().clamp(min=1)) * 255
                    prev["f"] = (img.clone(), z.clone(), T.clone())
                img = oc + (1 - oa) * img                  # car + path stay crisp and never ghost
                if h264 is not None:                       # NVENC: raw frame in, fMP4 fragments out (2 frames later)
                    h264.push(img.clamp(0, 1))
                    out, frag = [], h264.pop(timeout=0.004)
                    while frag is not None:
                        out.append(frag)
                        frag = h264.pop(timeout=0)
                    return out, i, cover, werr, nf_ms
                return encode_jpeg(img), i, cover, werr, nf_ms

            async with lock:
                jpg, i, cover, werr, nf_ms = await loop.run_in_executor(None, step)
            if h264 is not None and not sent_init and h264.init is not None:
                await sock.send_str(json.dumps({"type": "init"}))
                await sock.send_bytes(h264.init)
                sent_init = True
            ms = (time.time() - t0) * 1e3
            try:
                await sock.send_str(json.dumps({"type": "frame", "i": i, "t": st["t"], "ms": ms,
                                                "fix_ms": worker.ms if (worker and st["fix"] and not st["nf"]) else 0.0,
                                                "nf_ms": nf_ms,
                                                "cover": cover, "werr": werr, "scene": st["scene"]}))
                if isinstance(jpg, list):
                    if sent_init:
                        for frag in jpg:
                            await sock.send_bytes(frag)
                else:
                    await sock.send_bytes(jpg)
            except ConnectionResetError:
                break
            # frame pacing on an absolute clock (no drift from sleep overshoot): at most --max-fps; the GPU time
            # left goes to the diffusion keyframes
            nowp = time.time()
            due = nowp if (due is None or due < nowp - 0.1) else due
            due += 1.0 / a.max_fps
            await asyncio.sleep(max(0.0005, due - time.time()))
        rt.cancel()
        if h264 is not None:
            h264.close()
        return sock

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws)
    app.router.add_get("/front/{scene}/{i}.jpg", front)
    web.run_app(app, host="127.0.0.1", port=a.port, print=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    main()
