#!/usr/bin/env python3
"""DIY Tesla FSD v15 "Reality View".

Camera frames -> Apple Depth Pro 2 metric depth -> coloured world-space point memory (carved by what the cameras
see now) -> third-person chase camera render with the ego car and a path ribbon.

  python run.py av2 --log DATA/av2/<log id> --out OUT
  python run.py video --video DATA/youtube/clip.mp4 --out OUT
  python run.py grid --video DATA/youtube/grid.mp4 --cells 'front:120,0,840,540:0,...' --out OUT
"""
import argparse
import json
import math
import os
import shutil
import time

import cv2
import numpy as np
import torch

from rv.depth import DepthCache
from rv.geom import ChaseCam, inv_T, look_at, make_T, scale_K
from rv.memory import PointMemory, transform, unproject
from rv.render import FFmpegWriter, Splatter, car_points, draw_hud, ribbon_points

BLUE = torch.tensor([0.16, 0.52, 1.0])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def T32(T, dev):
    return torch.tensor(np.asarray(T), dtype=torch.float32, device=dev)


def get_engine(state, a):
    if state.get("engine") is None:
        from rv.depth import DepthEngine
        log(f"loading Depth Pro 2-{a.model} ...")
        state["engine"] = DepthEngine(a.model, a.device)
        log(f"  on {state['engine'].device}")
    return state["engine"]


# --------------------------------------------------------------------------------------------------- the loop
class OrbitCam:
    """Circles the car while it drives: shows the world is really 3D (and where it is not)."""

    def __init__(self, radius=13.0, up=5.5, period=24.0):
        self.radius, self.up, self.period = radius, up, period

    def pose(self, T_we, g_world, t):
        c = T_we[:3, 3].copy()
        c[2] = g_world
        yaw = math.atan2(T_we[1, 0], T_we[0, 0]) + math.pi + 2 * math.pi * t / self.period
        eye = c + np.array([self.radius * math.cos(yaw), self.radius * math.sin(yaw), self.up])
        return look_at(eye, c + np.array([0, 0, 1.0]))


class TopCam:
    def __init__(self, height=32.0, back=8.0, ahead=6.0):
        self.height, self.back, self.ahead = height, back, ahead

    def pose(self, T_we, g_world, t):
        c = T_we[:3, 3].copy()
        c[2] = g_world
        f = T_we[:3, 0].copy()
        f[2] = 0
        f /= np.linalg.norm(f) + 1e-9
        return look_at(c - self.back * f + np.array([0, 0, self.height]), c + self.ahead * f)


class ChaseView:
    def __init__(self, a):
        self.cam = ChaseCam(back=a.cam_back, up=a.cam_up)

    def pose(self, T_we, g_world, t):
        return self.cam.update(T_we, g_world)


class TeslaView(ChaseView):
    """Like Tesla's Reality View: higher and further back, looking down ~25-30 deg, the car small and low in frame."""

    def __init__(self, a):
        self.cam = ChaseCam(back=12.5, up=7.8, ahead=13.0, look_h=0.0, yaw_smooth=0.12)


VIEW_TYPES = {"tesla": TeslaView, "chase": ChaseView, "orbit": lambda a: OrbitCam(radius=8.5, up=7.0), "top": lambda a: TopCam()}


def interp_pose(T_a, T_b, s):
    if s <= 0 or T_b is None:
        return T_a.copy()
    Ti = T_a.copy()
    Ti[:3, 3] = (1 - s) * T_a[:3, 3] + s * T_b[:3, 3]
    ya, yb = math.atan2(T_a[1, 0], T_a[0, 0]), math.atan2(T_b[1, 0], T_b[0, 0])
    dy = (yb - ya + math.pi) % (2 * math.pi) - math.pi
    c, sn = math.cos(s * dy), math.sin(s * dy)
    Ti[:3, :3] = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]) @ T_a[:3, :3]
    return Ti


def export_snapshot(folder, k, mem, T_we, g_world, t, max_pts=450000):
    """Viewer snapshot: points relative to the ego position as int16 centimetres + uint8 colours."""
    n = len(mem)
    sel = torch.randperm(n, device=mem.xyz.device)[:max_pts] if n > max_pts else slice(None)
    origin = T_we[:3, 3]
    rel = ((mem.xyz[sel].cpu().numpy() - origin) * 100).round().clip(-32767, 32767).astype(np.int16)
    col = mem.rgb[sel].cpu().numpy().astype(np.uint8)
    name = f"f{k:04d}.bin"
    with open(os.path.join(folder, name), "wb") as f:
        f.write(np.array([len(rel)], np.uint32).tobytes())
        f.write(rel.tobytes())
        f.write(col.tobytes())
    return {"file": name, "t": float(t), "origin": origin.tolist(), "T_we": T_we.tolist(), "ground": g_world,
            "n": int(len(rel))}


def sky_and_ground(spl, T_cw, g_world, road_rgb, car_xy, dev, radius=90.0):
    """Background per pixel: road plane (local road colour, fading out) below the horizon, sky gradient above.
    Returns colour (H*W, 3) and depth (H*W) (inf for sky)."""
    W, H, f = spl.W, spl.H, spl.f
    if not hasattr(spl, "_dirs"):
        v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        spl._dirs = torch.stack([(u - W / 2) / f, (v - H / 2) / f, torch.ones_like(u, dtype=torch.float32)], -1).view(-1, 3)
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    eye = -R.T @ t
    dw = spl._dirs @ R                       # world directions (rows), camera z = 1
    tz = (g_world - eye[2]) / dw[:, 2]
    hit = (dw[:, 2] < -1e-4) & (tz > 0)
    p = eye[None, :2] + dw[:, :2] * tz[:, None]
    dist = (p - car_xy[None]).norm(dim=1)
    hit &= dist < radius
    sky = spl.bg.view(-1, 3)
    road = road_rgb[None].expand_as(sky)
    fade = (1 - (dist / radius).clamp(0, 1) ** 2)[:, None]
    col = torch.where(hit[:, None], road * fade + sky * (1 - fade), sky)
    depth = torch.where(hit, tz, torch.full_like(tz, float("inf")))
    return col, depth


def grade(img, contrast=1.08, sat=1.12, vignette=0.18):
    """Game-like finish: gentle S-curve, a bit more saturation, soft vignette. img (H, W, 3) 0..1."""
    H, W = img.shape[:2]
    lum = (img * torch.tensor([0.299, 0.587, 0.114], device=img.device)).sum(-1, keepdim=True)
    img = lum + (img - lum) * sat
    img = ((img - 0.5) * contrast + 0.5).clamp(0, 1)
    img = img * img * (3 - 2 * img) * 0.35 + img * 0.65              # S-curve blend
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=img.device), torch.linspace(-1, 1, W, device=img.device),
                            indexing="ij")
    v = 1 - vignette * ((xx ** 2 + yy ** 2) / 2).clamp(0, 1)
    return img * v[..., None]


def reality_loop(a, frames, track, times, out_prefix, title, ground_known=None, ref=None):
    """frames: callable i -> list of (T_world_cam 4x4, K (cache res), depth float32 (h,w) 0=invalid, rgb uint8,
    mask uint8 (h,w) 1 = moving-object pixel, or None). track: [T_world_ego] per input frame; times: seconds.
    Writes <out_prefix>_<view>.mp4 for each view in a.views (+ _<view>_clean.mp4 and _ref.mp4 for fix.py)."""
    dev = torch.device(a.fuse_device)
    mem = PointMemory(voxel=a.voxel, radius=a.radius, max_age=a.max_age, device=dev)
    spl = Splatter(a.W, a.H, a.fov, dev)
    mesh = gsr = None
    if a.render == "mesh" or a.live != "none":
        from rv.mesh import MeshRenderer, depth_mesh
        mesh = MeshRenderer(a.W, a.H, spl.f)
    if a.static == "gs":
        from rv.gs import GaussianRenderer
        gsr = GaussianRenderer(a.W, a.H, spl.f)
    live_mode = a.live if a.live != "auto" else ("all" if a.render == "mesh" and a.static != "gs" else "objects")
    car_P, car_C = car_points()
    car_P, car_C = torch.from_numpy(car_P).to(dev), torch.from_numpy(car_C).to(dev)
    views = {v: VIEW_TYPES[v](a) for v in a.views.split(",")} if a.views != "none" else {}
    pos = np.array([T[:3, 3] for T in track])
    fps_out = a.out_fps or (len(times) - 1) / max(times[-1] - times[0], 1e-6) * a.interp
    writers = {v: FFmpegWriter(f"{out_prefix}_{v}.mp4", a.W, a.H, fps_out, ffmpeg=a.ffmpeg) for v in views}
    # scene bundle: the whole drive fused (no pruning) + moving objects per frame, for the 3D viewer / streaming
    bdir = a.bundle or None
    if bdir:
        for sub in ("objects", "front"):
            os.makedirs(os.path.join(bdir, sub), exist_ok=True)
        arch = PointMemory(voxel=a.voxel, radius=1e9, max_age=1e9, device=dev)
        objm = PointMemory(voxel=a.obj_voxel, device=dev)
        bframes = []
    clean_views = [v for v in a.clean_views.split(",") if v in views] if a.clean_views else []
    for v in clean_views:
        writers[v + "_clean"] = FFmpegWriter(f"{out_prefix}_{v}_clean.mp4", a.W, a.H, fps_out, ffmpeg=a.ffmpeg, crf=12)
    if clean_views and ref is not None:
        writers["ref"] = FFmpegWriter(f"{out_prefix}_ref.mp4", a.W, a.H, fps_out, ffmpeg=a.ffmpeg, crf=16)
    vdir = None
    snaps = []
    if a.export_every:
        vdir = out_prefix + "_viewer"
        os.makedirs(vdir, exist_ok=True)
    g_ego = ground_known if ground_known is not None else 0.0
    road_rgb = torch.tensor([0.42, 0.42, 0.44], device=dev)
    tf = tr = 0.0
    n_out = 0
    import cv2 as _cv2
    for i in range(len(track)):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        cams, P, C, insets, live, OP, OC, OK = [], [], [], [], [], [], [], []
        for T_wc, K, depth, rgb, mask in frames(i):
            d = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).to(dev)
            Kt = T32(K, dev)
            T_wc_t = T32(T_wc, dev)
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev)
            m_c = torch.from_numpy(np.ascontiguousarray(mask)).to(dev) if mask is not None else None   # class codes
            m_t = m_c > 0 if m_c is not None else None
            cams.append((T32(inv_T(T_wc), dev), Kt, d))
            pc, pix = unproject(d, Kt, stride=a.stride, min_depth=a.min_depth)
            keep = pc[:, 2] < a.max_depth
            if m_t is not None:
                mo = m_t.view(-1)[pix] & keep
                keep &= ~m_t.view(-1)[pix]                  # moving objects never enter the memory
                if bdir:
                    OP.append(transform(T_wc_t, pc[mo]))
                    OC.append(rgb_t.view(-1, 3)[pix[mo]])
                    OK.append(m_c.view(-1)[pix[mo]])         # YOLO class code per object point (rv/segment.py)
            P.append(transform(T_wc_t, pc[keep]))
            C.append(rgb_t.view(-1, 3)[pix[keep]])
            insets.append(rgb)
            if mesh is not None and live_mode != "none":
                lm = m_t if (live_mode == "objects" and m_t is not None) else None
                if live_mode == "all" or lm is not None:
                    live.append(depth_mesh(d, Kt, T_wc_t, rgb_t, min_depth=a.min_depth, max_depth=a.max_depth, mask=lm))
        P, C = torch.cat(P), torch.cat(C)
        T_we = track[i]
        T_ew = T32(inv_T(T_we), dev)
        pe = transform(T_ew, P)
        if ground_known is None:
            sel = (pe[:, 0] > 3) & (pe[:, 0] < 16) & (pe[:, 1].abs() < 3.5) & (pe[:, 2] < 1.0)
            if sel.sum() > 300:
                gz = float(torch.quantile(pe[sel][:, 2][:200000], 0.3))
                g_ego = gz if i == 0 else 0.9 * g_ego + 0.1 * gz

        def in_car(x):
            return (x[:, 0] > -1.4) & (x[:, 0] < 4.0) & (x[:, 1].abs() < 1.25) & (x[:, 2] < g_ego + 2.2)

        keep = ~in_car(pe)
        P, C, pe = P[keep], C[keep], pe[keep]
        roadsel = (pe[:, :2].norm(dim=1) < 14) & ((pe[:, 2] - g_ego).abs() < 0.15)
        if roadsel.sum() > 500:
            road_rgb = 0.9 * road_rgb + 0.1 * C[roadsel].float().mean(0) / 255
        if a.memory == "fuse":
            mem.carve(cams, keep_surface=True)
            mem.fuse_insert(P, C, times[i], wmax=a.wmax)
        else:
            mem.carve(cams)
            mem.insert(P, C, times[i])
            mem.dedupe()
        mem.prune(T32(T_we[:3, 3], dev), times[i])
        if bdir:
            if a.memory == "fuse":
                arch.carve(cams, keep_surface=True)
                arch.fuse_insert(P, C, times[i], wmax=a.wmax)
            g_b = float((T_we @ np.array([0, 0, g_ego, 1]))[2])
            ob = None
            if OP:
                ox, oc, ok = torch.cat(OP), torch.cat(OC), torch.cat(OK)
                oe = transform(T_ew, ox)
                k2 = ~in_car(oe)
                if k2.any():
                    ox, oc, ok = objm.reduce_labelled(ox[k2], oc[k2], ok[k2])
                    ob = f"objects/f{i:05d}.npz"
                    np.savez(os.path.join(bdir, ob), xyz=ox.cpu().numpy().astype(np.float32), rgb=oc.cpu().numpy(),
                             cls=ok.cpu().numpy())
            fr = f"front/f{i:05d}.jpg"
            fimg = ref(i) if ref is not None else insets[0]
            fimg = _cv2.resize(np.ascontiguousarray(fimg), (640, int(640 * fimg.shape[0] / fimg.shape[1])))
            _cv2.imwrite(os.path.join(bdir, fr), fimg[..., ::-1], [_cv2.IMWRITE_JPEG_QUALITY, 88])
            bframes.append({"t": float(times[i]), "T_we": T_we.tolist(), "ground": g_b, "objects": ob, "front": fr})
        lv = lc = lf = lfn = lfc = None
        if live:
            off, V, Cl, Fs, FN, FC = 0, [], [], [], [], []
            for vv, cc, ff, nn, cen in live:
                ve = transform(T_ew, vv)
                fk = ~in_car(ve)[ff.long()].any(1)
                V.append(vv)
                Cl.append(cc)
                Fs.append(ff[fk] + off)
                FN.append(nn[fk])
                FC.append(cen[fk])
                off += vv.shape[0]
            lv, lc, lf = torch.cat(V), torch.cat(Cl), torch.cat(Fs).int()
            lfn, lfc = torch.cat(FN), torch.cat(FC)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tf += time.time() - t0
        g_snap = float((T_we @ np.array([0, 0, g_ego, 1]))[2])
        if vdir and i % a.export_every == 0:
            snaps.append(export_snapshot(vdir, len(snaps), mem, T_we, g_snap, times[i]))

        # ---- render (interp sub-frames between this pose and the next)
        ref_img = None
        if "ref" in writers:
            ref_img = _cv2.resize(np.ascontiguousarray(ref(i)), (a.W, a.H), interpolation=_cv2.INTER_AREA)
        sigma = (mem.voxel * a.gs_scale) if gsr is not None else None
        for k in range(a.interp):
            t1 = time.time()
            s = k / a.interp
            Ti = interp_pose(T_we, track[i + 1] if i + 1 < len(track) else None, s)
            g_world = float((Ti @ np.array([0, 0, g_ego, 1]))[2])
            T_car = Ti.copy()
            T_car[:3, 3] = (Ti @ np.array([0, 0, g_ego, 1]))[:3]
            car_w = transform(T32(T_car, dev), car_P)
            car_xy = T32(T_car[:2, 3], dev)
            tnow = times[i] + s * ((times[i + 1] - times[i]) if i + 1 < len(times) else 0)
            v_kmh = 0.0
            if 0 < i < len(track) - 1:
                v_kmh = np.linalg.norm(pos[i + 1] - pos[i - 1]) / max(times[i + 1] - times[i - 1], 1e-3) * 3.6
            for vname, view in views.items():
                T_cw = T32(view.pose(Ti, g_world, tnow), dev)
                if gsr is not None:
                    bg_c, bg_z = (sky_and_ground(spl, T_cw, g_world, road_rgb, car_xy, dev) if a.ground
                                  else (spl.bg.view(-1, 3), torch.full((a.H * a.W,), float("inf"), device=dev)))
                    nf = tuple(float(x) for x in a.near_fade.split(",")) if a.near_fade else None
                    gc, ga, gz = gsr.render(T_cw, mem.xyz, mem.rgb, sigma, near_fade=nf)
                    color = (gc + (1 - ga) * bg_c.view(a.H, a.W, 3)).view(-1, 3)
                    zbuf = torch.where(torch.isfinite(gz), gz, bg_z.view(a.H, a.W)).view(-1)
                else:
                    size = torch.full((len(mem),), a.voxel * a.splat, device=dev)
                    zbuf, color = spl.splat(T_cw, mem.xyz, mem.rgb, size, max_r=a.max_r)
                if mesh is not None and lf is not None:
                    mz, mc = mesh.render(T_cw, lv, lc, lf, lfn, lfc)
                    use = torch.isfinite(mz) & (mz <= zbuf * 1.03 + 0.15)   # live surfaces win at about the same depth
                    zbuf = torch.where(use, mz, zbuf)
                    color = torch.where(use[:, None], mc, color)
                cz, cc = spl.splat(T_cw, car_w, car_C, 0.06, max_r=a.max_r)
                car_mask = torch.isfinite(cz) & (cz <= zbuf + 1e-3)
                zbuf = torch.where(car_mask, cz, zbuf)
                color = torch.where(car_mask[:, None], cc, color)
                if gsr is None:
                    zbuf, color = spl.fill_holes(zbuf, color, iters=a.fill)
                    img = spl.compose(zbuf, color, fog=a.fog)
                else:
                    fa = torch.exp(-zbuf.clamp(max=1e4) / a.fog)[:, None]
                    fa = torch.where(torch.isfinite(zbuf)[:, None], fa, torch.ones_like(fa))
                    img = (color * fa + spl.fog_color * (1 - fa)).view(a.H, a.W, 3)
                fut = [j for j in range(i, len(track)) if times[j] - tnow < a.path_s]
                if len(fut) > 2:
                    nose = (T_car @ np.array([3.7, 0, 0, 1]))[:3]            # start at the front bumper
                    ahead = [p for p in pos[fut[2:]] if (inv_T(T_car) @ np.r_[p, 1])[0] > 3.7]
                    fp = np.concatenate([nose[None], np.array(ahead).reshape(-1, 3)])
                    RP, RA, RC = ribbon_points(fp, g_world)
                    if len(RP):
                        a8 = torch.from_numpy(np.stack([RA * 255, RC * 255, RC * 0], 1).astype(np.uint8)).to(dev)
                        rz, rc = spl.splat(T_cw, torch.from_numpy(RP).to(dev), a8, 0.09, max_r=2)
                        vis = torch.isfinite(rz) & ((rz <= zbuf * 1.12 + 1.5) | torch.isinf(zbuf)) & ~car_mask
                        al = (rc[:, 0] * vis).view(a.H, a.W, 1)
                        ch = rc[:, 1].view(a.H, a.W, 1)
                        rcol = BLUE.to(dev) * (1 - ch) + torch.tensor([0.95, 0.97, 1.0], device=dev) * ch
                        img = img * (1 - al) + rcol * al
                if a.grade:
                    img = grade(img)
                raw = (img.clamp(0, 1) * 255).byte().cpu().numpy()
                hud = [f"{v_kmh:4.0f} km/h", f"{title} | {vname}", f"memory {len(mem) / 1e6:.2f}M"]
                writers[vname].write(draw_hud(raw, hud, insets=insets if a.insets else None, inset_h=a.inset_h))
                if vname in clean_views:
                    writers[vname + "_clean"].write(raw)
            if ref_img is not None:
                writers["ref"].write(ref_img)
            n_out += 1
            tr += time.time() - t1
        if i % 20 == 0:
            log(f"  frame {i}/{len(track)}  memory {len(mem) / 1e6:.2f}M  fuse {tf / (i + 1) * 1e3:.0f} ms  "
                f"render {tr / max(n_out, 1) * 1e3:.0f} ms ({len(views)} views)")
    for w in writers.values():
        w.close()
    if bdir:
        np.savez(os.path.join(bdir, "static.npz"), xyz=arch.xyz.cpu().numpy().astype(np.float32),
                 rgb=arch.rgb.cpu().numpy(), w=arch.w.cpu().numpy().astype(np.float32),
                 sigma=np.float32(a.voxel * a.gs_scale), voxel=np.float32(a.voxel))
        with open(os.path.join(bdir, "timeline.json"), "w") as f:
            json.dump({"title": title, "fps": float((len(times) - 1) / max(times[-1] - times[0], 1e-6)),
                       "voxel": a.voxel, "sigma": a.voxel * a.gs_scale, "obj_voxel": a.obj_voxel,
                       "obj_sigma": a.obj_voxel * a.gs_scale,
                       "car": {"length": 4.65, "width": 1.9, "height": 1.47, "rear_overhang": 1.0},
                       "frames": bframes}, f)
        log(f"  bundle: {len(arch) / 1e6:.2f}M static Gaussians, {len(bframes)} frames -> {bdir}")
    if vdir:
        with open(os.path.join(vdir, "index.json"), "w") as f:
            json.dump({"title": title, "fps": 1.0 / max(times[1] - times[0], 1e-3) / a.export_every if len(times) > 1
                       else 1, "frames": snaps}, f)
    return {"frames_in": len(track), "frames_out": n_out, "fps_out": fps_out, "views": list(views),
            "static": a.static, "live": live_mode, "memory": a.memory, "fuse_ms": tf / len(track) * 1e3,
            "render_ms_per_frame_all_views": tr / max(n_out, 1) * 1e3, "prefix": out_prefix}


# --------------------------------------------------------------------------------------------------- nuScenes
def get_segmenter(state, a):
    if state.get("seg") is None:
        from rv.segment import Segmenter
        log(f"loading {a.seg_model} ...")
        state["seg"] = Segmenter(a.seg_model, device=a.device or "cuda")
    return state["seg"]


def run_multicam(a, sc, label, order):
    """Shared path for calibrated surround rigs (nuScenes, Argoverse 2): depth (+ masks) per camera, then the loop."""
    if a.exclude_cams:                       # held-out cameras (stage-2 training pairs): not in the map
        ex = set(a.exclude_cams.split(","))
        sc.cams = [c for c in sc.cams if c not in ex]
        order = [c for c in order if c not in ex]
    log(f"{sc.name}: {sc.description} | {len(sc.master)} synced frames, cams {sc.cams}")
    sizes = {c: cv2.imread(sc.frames[c][0].path).shape[1::-1] for c in sc.cams}      # (w, h) per camera
    cache = DepthCache(os.path.join(a.cache, f"v3_{sc.name}_{a.model}_{a.depth_w}"))
    state, stats = {}, {"depth": {}}

    def infer_size(c):
        W0, H0 = sizes[c]
        s = a.depth_w / max(W0, H0)
        return int(round(W0 * s / 16) * 16), int(round(H0 * s / 16) * 16)

    def read(c, f):
        return cv2.cvtColor(cv2.resize(cv2.imread(f.path), infer_size(c), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    for cam in sc.cams:
        need = max(m[cam] for _, m in sc.master) + 1
        if not cache.has(cam) or cache.load(cam)[2]["n"] < need:
            eng = get_engine(state, a)
            cache.build(cam, eng, (read(cam, f) for f in sc.frames[cam][:need]),
                        f_px=sc.frames[cam][0].K[0, 0] * infer_size(cam)[0] / sizes[cam][0], log=log)
        if a.segment and (cache.load_mask(cam) is None or len(cache.load_mask(cam)) < need
                          or not cache.mask_has_classes(cam)):    # older 0/1 masks: rebuilt with class codes
            seg = get_segmenter(state, a)
            cache.build_masks(cam, seg, [read(cam, f) for f in sc.frames[cam][:need]], log=log)
        stats["depth"][cam] = cache.load(cam)[2]
    data = {c: cache.load(c) for c in sc.cams}
    masks = {c: cache.load_mask(c) if a.segment else None for c in sc.cams}

    def frames(i):
        _, m = sc.master[i]
        out = []
        for c in order:
            D, R, _ = data[c]
            cf = sc.frames[c][m[c]]
            d = np.asarray(D[m[c]], dtype=np.float32)
            h, w = d.shape
            W0, H0 = sizes[c]
            mk = np.asarray(masks[c][m[c]]) if masks[c] is not None else None
            out.append((cf.T_world_ego @ cf.T_ego_cam, scale_K(cf.K, w / W0, h / H0), d, np.asarray(R[m[c]]), mk))
        return out

    track = sc.ego_track()
    times = [t for t, _ in sc.master]
    os.makedirs(a.out, exist_ok=True)
    prefix = os.path.join(a.out, f"reality_{sc.name}")
    title = f"DIY Reality View | Depth Pro 2-{a.model} | {len(sc.cams)} cams | {label}"

    def ref(i):
        cf = sc.frames[sc.cams[0]][sc.master[i][1][sc.cams[0]]]
        im = cv2.cvtColor(cv2.imread(cf.path), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        if h > w:                                   # portrait front camera (AV2): a 16:9 band around the horizon
            bh = int(w * 9 / 16)
            y0 = int(np.clip(h * 0.42 - bh / 2, 0, h - bh))
            im = im[y0:y0 + bh]
        return im

    stats["render"] = reality_loop(a, frames, track, times, prefix, title, ref=ref)
    finish(a, stats, f"stats_{sc.name}.json")


def cmd_nuscenes(a):
    from rv.sources import load_nuscenes
    sc = load_nuscenes(a.data, a.scene, max_frames=a.frames)
    run_multicam(a, sc, f"nuScenes {sc.name}",
                 [c for c in ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK",
                              "CAM_BACK_RIGHT") if c in sc.cams])


def cmd_rig(a):
    from rv.sources import load_rig
    sc = load_rig(a.rig, max_frames=a.frames, every=a.every)
    pref = ["camera_cross_left_120fov", "camera_front_wide_120fov", "camera_cross_right_120fov",
            "camera_rear_left_70fov", "camera_rear_tele_30fov", "camera_rear_right_70fov"]
    run_multicam(a, sc, a.label or sc.name, [c for c in pref if c in sc.cams] + [c for c in sc.cams if c not in pref])


def cmd_av2(a):
    from rv.sources import load_av2
    sc = load_av2(a.log, max_frames=a.frames, every=a.every)
    run_multicam(a, sc, f"Argoverse 2 {sc.name[4:]}",
                 ["ring_side_left", "ring_front_left", "ring_front_center", "ring_front_right", "ring_side_right",
                  "ring_rear_left", "ring_rear_right"])


# --------------------------------------------------------------------------------------------------- videos
GRID_YAW = {"front": 0, "left_pillar": 55, "right_pillar": -55, "left_repeater": 125, "right_repeater": -125,
            "back": 180}


def parse_cells(spec):
    cells = []
    for part in spec.split(";"):
        name, rect, *rest = part.split(":")
        x0, y0, x1, y1 = (int(v) for v in rect.split(","))
        yaw = float(rest[0]) if rest else float(GRID_YAW.get(name, 0))
        cells.append((name, (x0, y0, x1 - x0, y1 - y0), yaw))
    return cells


def cmd_video(a, cells=None):
    """Single camera (cells=None) or a grid video split into cameras with guessed yaws (first cell = VO camera)."""
    from rv.sources import VideoReader
    from rv.vo import ground_frame, track as vo_track
    cells = cells or [("front", tuple(a.crop) if a.crop else None, 0.0)]
    base = os.path.splitext(os.path.basename(a.video))[0]
    tag = f"v3_{base}_{a.start:g}_{a.duration:g}_{a.model}_{a.depth_w}_{a.every}"
    cache = DepthCache(os.path.join(a.cache, tag))
    state, stats = {}, {"depth": {}}
    for name, crop, _ in cells:
        if not cache.has(name):
            eng = get_engine(state, a)
            rd = VideoReader(a.video, a.start, a.duration, resize_w=a.depth_w, crop=crop, every=a.every)
            fr = (img for _, img in rd)
            cache.build(name, eng, fr, f_px=None, log=log)
        stats["depth"][name] = cache.load(name)[2]
    data = {n: cache.load(n) for n, _, _ in cells}
    vmasks = {}
    if a.segment:
        for name, crop, _ in cells:
            if cache.load_mask(name) is None or not cache.mask_has_classes(name):
                rd0 = VideoReader(a.video, a.start, a.duration, resize_w=a.depth_w, crop=crop, every=a.every)
                cache.build_masks(name, get_segmenter(state, a), [img for _, img in rd0], log=log)
            vmasks[name] = cache.load_mask(name)
    rd = VideoReader(a.video, a.start, a.duration, every=a.every)
    n = min(data[c[0]][2]["n"] for c in cells)
    times = [k * a.every / rd.fps for k in range(n)]
    if a.frames:
        n = min(n, a.frames)
        times = times[:n]

    def Kof(name):
        D, _, meta = data[name]
        h, w = D.shape[1:]
        iw, ih = meta["infer_size"]
        f = meta["f_px_infer"] * w / iw
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    vo_cam = cells[0][0]
    Dv, Rv, _ = data[vo_cam]
    Kv = Kof(vo_cam)
    grays = [cv2.cvtColor(np.asarray(Rv[k]), cv2.COLOR_RGB2GRAY) for k in range(n)]
    depths = [np.asarray(Dv[k], dtype=np.float32) for k in range(n)]
    # hood / dashboard: ignore the bottom rows for features and points
    hood = int(depths[0].shape[0] * (1 - a.hood))
    for d in depths:
        d[hood:] = 0
    T_c0_c = vo_track(grays, depths, Kv, log=log)
    T_cam_ego, h_cam = ground_frame(depths[: min(12, n)], Kv)
    log(f"  ground: camera {h_cam:.2f} m above the road")
    T_ego_cam = inv_T(T_cam_ego)
    track = [T_ego_cam @ T @ T_cam_ego for T in T_c0_c]
    extr = {}
    for name, _, yaw in cells:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rz = make_T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.zeros(3))
        extr[name] = Rz @ T_ego_cam if name != vo_cam else T_ego_cam  # same mount point, rotated about z

    def frames(i):
        out = []
        for name, _, _ in cells:
            D, R, _ = data[name]
            d = np.asarray(D[i], dtype=np.float32).copy()
            if name == vo_cam:
                d[hood:] = 0
            mk = np.asarray(vmasks[name][i]) if vmasks.get(name) is not None else None
            out.append((track[i] @ extr[name], Kof(name), d, np.asarray(R[i]), mk))
        return out

    os.makedirs(a.out, exist_ok=True)
    prefix = os.path.join(a.out, f"reality_{base}")
    title = f"DIY Reality View | Depth Pro 2-{a.model} | {len(cells)} cam | {base}"
    stats["render"] = reality_loop(a, frames, track[:n], times, prefix, title, ground_known=0.0,
                                   ref=lambda i: np.asarray(data[vo_cam][1][i]))
    stats["camera_height_m"] = h_cam
    finish(a, stats, f"stats_{base}.json")


def finish(a, stats, name):
    p = os.path.join(a.out, name)
    with open(p, "w") as f:
        json.dump(stats, f, indent=1, default=float)
    log("done:", json.dumps(stats["render"], default=float))


def cmd_bench(a):
    """Depth fps on this machine at a few sizes (synthetic frames)."""
    from rv.depth import DepthEngine
    res = {}
    for size in a.sizes.split(","):
        eng = DepthEngine(size, a.device)
        for w in (640, 768, 1024):
            h = int(round(w * 9 / 16 / 16) * 16)
            frames = [np.random.randint(0, 255, (h, w, 3), np.uint8) for _ in range(48)]
            list(eng.video(frames[:16], f_px=w))  # warm up
            t = time.time()
            list(eng.video(frames, f_px=w))
            res[f"{size}@{w}x{h}"] = 48 / (time.time() - t)
            log(f"  {size} {w}x{h}: {res[f'{size}@{w}x{h}']:.1f} fps on {eng.device}")
        del eng
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bench.json"), "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    home = os.environ.get("RV_HOME", os.path.expanduser("~/realityview"))

    def common(p):
        p.add_argument("--out", default="out")
        p.add_argument("--cache", default=os.path.join(home, "cache"))
        p.add_argument("--model", default="S", help="Depth Pro 2 size: S, B, L, H")
        p.add_argument("--device", default=None, help="depth device (default cuda > mps > cpu)")
        p.add_argument("--fuse-device", default="cpu")
        p.add_argument("--depth-w", type=int, default=768)
        p.add_argument("--frames", type=int, default=None)
        p.add_argument("--W", type=int, default=1280)
        p.add_argument("--H", type=int, default=720)
        p.add_argument("--fov", type=float, default=62)
        p.add_argument("--voxel", type=float, default=0.10)
        p.add_argument("--splat", type=float, default=1.3, help="splat size in voxels")
        p.add_argument("--max-r", type=int, default=4)
        p.add_argument("--fill", type=int, default=4)
        p.add_argument("--fog", type=float, default=220)
        p.add_argument("--stride", type=int, default=1)
        p.add_argument("--min-depth", type=float, default=1.0)
        p.add_argument("--max-depth", type=float, default=60)
        p.add_argument("--radius", type=float, default=70)
        p.add_argument("--max-age", type=float, default=12)
        p.add_argument("--interp", type=int, default=2, help="render sub-frames per input frame")
        p.add_argument("--out-fps", type=float, default=None)
        p.add_argument("--path-s", type=float, default=4.0)
        p.add_argument("--cam-back", type=float, default=10.5)
        p.add_argument("--cam-up", type=float, default=4.8)
        p.add_argument("--insets", type=int, default=1)
        p.add_argument("--inset-h", type=int, default=96)
        p.add_argument("--views", default="chase", help="comma list: chase, orbit, top")
        p.add_argument("--render", default="points", choices=["points", "mesh"], help="mesh needs CUDA + nvdiffrast")
        p.add_argument("--clean-views", default="", help="views also written clean (no HUD) for fix.py")
        p.add_argument("--static", default="points", choices=["points", "gs"], help="memory as point splats or Gaussians")
        p.add_argument("--live", default="auto", choices=["auto", "all", "objects", "none"],
                       help="live depth meshes: all pixels, only moving objects (needs --segment), or none")
        p.add_argument("--memory", default="newest", choices=["newest", "fuse"], help="voxel: newest point or running mean")
        p.add_argument("--wmax", type=float, default=8.0, help="fusion: cap of a voxel's running weight")
        p.add_argument("--gs-scale", type=float, default=0.7, help="Gaussian sigma in voxels")
        p.add_argument("--segment", type=int, default=0, help="mask moving objects with YOLO (CUDA)")
        p.add_argument("--seg-model", default="yolo11x-seg.pt")
        p.add_argument("--ground", type=int, default=1, help="gs: fill the road plane under/around the car")
        p.add_argument("--grade", type=int, default=0, help="game-like colour grade + vignette")
        p.add_argument("--near-fade", default="", help="gs: 'd0,d1' metres - splats near the camera fade out")
        p.add_argument("--bundle", default="", help="write a scene bundle (whole-drive static map + objects) here")
        p.add_argument("--obj-voxel", type=float, default=0.04, help="bundle: voxel for moving-object points")
        p.add_argument("--exclude-cams", default="", help="cameras left out of the map (held out for training pairs)")
        p.add_argument("--export-every", type=int, default=0, help="viewer snapshot every N input frames (0 = off)")
        p.add_argument("--ffmpeg", default=os.environ.get("MACRUN_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg")

    p = sub.add_parser("nuscenes")
    common(p)
    p.add_argument("--data", required=True)
    p.add_argument("--scene", required=True)
    p.set_defaults(fn=cmd_nuscenes)
    p = sub.add_parser("av2")
    common(p)
    p.add_argument("--log", required=True, help="Argoverse 2 sensor log folder")
    p.add_argument("--every", type=int, default=1, help="use every Nth frame (20 Hz source)")
    p.set_defaults(fn=cmd_av2)
    p = sub.add_parser("rig")
    common(p)
    p.add_argument("--rig", required=True, help="rig folder (rig.json + pinhole images)")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--label", default="")
    p.set_defaults(fn=cmd_rig)
    for name in ("video", "grid"):
        p = sub.add_parser(name)
        common(p)
        p.add_argument("--video", required=True)
        p.add_argument("--start", type=float, default=0)
        p.add_argument("--duration", type=float, default=30)
        p.add_argument("--every", type=int, default=2, help="use every Nth video frame")
        p.add_argument("--hood", type=float, default=0.12, help="bottom fraction ignored (hood)")
        if name == "video":
            p.add_argument("--crop", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"))
            p.set_defaults(fn=cmd_video)
        else:
            p.add_argument("--cells", required=True, help="name:x0,y0,x1,y1[:yaw];...  first = VO camera")
            p.set_defaults(fn=lambda a: cmd_video(a, parse_cells(a.cells)))
    p = sub.add_parser("bench")
    p.add_argument("--sizes", default="S,B")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="out")
    p.set_defaults(fn=cmd_bench)
    a = ap.parse_args()
    torch.set_num_threads(max(1, int(os.environ.get("RV_THREADS", os.cpu_count() or 4))))
    a.fn(a)


if __name__ == "__main__":
    main()
