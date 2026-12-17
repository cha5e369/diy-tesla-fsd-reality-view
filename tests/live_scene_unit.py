"""The semantic map and the scene builder on their own, without the server or the odometry: the synthetic street is
rendered from a camera rig moving along it with its TRUE poses, the ground-truth depth and classes are fused into a
VoxelMap, the SceneBuilder runs every half second, and what it finds is compared with the street's truth.

  python tests/live_scene_unit.py [--seconds 10] [--voxel 0.15] [--cell 0.3] [--noise 0.15] [--cams front,left,right]

Checks: the class of the map's voxels (vs SyntheticWorld.semantic_at); the street surface (road / sidewalk / lane
markings vs the layout); poles, traffic signs, traffic lights and trees found where they are (recall, precision,
position error); building fronts found with their height; identities stable from one rebuild to the next.
--noise corrupts the true classes like a per-frame network would (rv/live/semantics.corrupt).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rv.live.camera import mount_to_T  # noqa: E402
from rv.live.scene import SceneBuilder  # noqa: E402
from rv.live.semantics import SEM, corrupt  # noqa: E402
from rv.live.synthetic import FRONT_Y, SyntheticSource, SyntheticWorld  # noqa: E402
from rv.live.voxelmap import VoxelMap  # noqa: E402

MOUNTS = {"front": dict(x=1.9, z=1.4, pitch=4), "left": dict(x=1.2, y=0.9, z=1.3, yaw=90, pitch=8),
          "right": dict(x=1.2, y=-0.9, z=1.3, yaw=-90, pitch=8), "rear": dict(x=-0.9, z=1.2, yaw=180, pitch=6)}


def run(a):
    world = SyntheticWorld(speed=a.speed)
    cams = [SyntheticSource(n, world, mount_to_T(**MOUNTS[n]), hfov=90 if n == "front" else 100, size=(384, 216))
            for n in a.cams.split(",")]
    vm = VoxelMap(a.voxel, "cpu", radius=a.radius, carve_range=25.0)
    sb = SceneBuilder(vm, cell=a.cell, radius=a.radius)
    rng = np.random.default_rng(1)
    ids_prev, stable, total = {}, 0, 0
    snaps = []
    t_render = t_fuse = t_scene = 0.0
    n_scene = 0
    t = 0.0
    while t <= a.seconds + 1e-6:
        T_we = world.ego_pose(t)
        P, C, Wc, S, views = [], [], [], [], []
        for cam in cams:
            t0 = time.perf_counter()
            rgb, z, lab, sem, _ = cam.render_at(t)
            t_render += time.perf_counter() - t0
            if a.noise:
                sem = corrupt(sem, a.noise, rng)
            K = cam.K
            h, w = z.shape
            v, u = np.mgrid[0:h:2, 0:w:2]
            d = z[::2, ::2]
            ok = (d > 0.8) & (d < a.max_depth) & (lab[::2, ::2] == 0) & (sem[::2, ::2] != SEM["sky"])
            pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)[ok]
            T_wc = T_we @ cam.T_ego_cam
            P.append(pc @ T_wc[:3, :3].T + T_wc[:3, 3])
            C.append(rgb[::2, ::2][ok])
            Wc.append(np.clip(8.0 / d[ok], 0.2, 1.0))
            S.append(sem[::2, ::2][ok])
            Tt = torch.tensor(T_wc, dtype=torch.float32)
            views.append((torch.linalg.inv(Tt), torch.tensor(K, dtype=torch.float32), torch.from_numpy(z), Tt[:3, 3]))
        t0 = time.perf_counter()
        vm.integrate(torch.tensor(np.concatenate(P), dtype=torch.float32), torch.from_numpy(np.concatenate(C)),
                     torch.tensor(np.concatenate(Wc), dtype=torch.float32), t, views,
                     torch.tensor(T_we[:2, 3], dtype=torch.float32), sem=torch.from_numpy(np.concatenate(S)))
        t_fuse += time.perf_counter() - t0
        if round(t * 10) % 5 == 0 and t > 0:
            t0 = time.perf_counter()
            sc = sb.build(T_we[:2, 3], float(T_we[2, 3]), t)
            t_scene += time.perf_counter() - t0
            n_scene += 1
            ids = {it["id"]: it for it in sc["items"]}
            if t >= 4.0 and round(t * 10) % 20 == 0:
                snaps.append((float(T_we[0, 3]), [dict(it) for it in sc["items"]]))
            for iid, it in ids_prev.items():                     # identities kept from one rebuild to the next
                if "x" not in it:
                    continue
                if math.hypot(it["x"] - T_we[0, 3], it["y"] - T_we[1, 3]) < a.radius - 8:
                    total += 1
                    stable += iid in ids
            ids_prev = ids
        t += 0.1
    return world, vm, sb, sc, T_we, dict(stable=stable, total=total, render=t_render, fuse=t_fuse, scene=t_scene,
                                         n_scene=n_scene, snaps=snaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--voxel", type=float, default=0.15)
    ap.add_argument("--cell", type=float, default=0.3)
    ap.add_argument("--radius", type=float, default=45.0)
    ap.add_argument("--max-depth", type=float, default=30.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--cams", default="front,left,right")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    world, vm, sb, sc, T_we, st = run(a)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg)
        ok &= bool(cond)

    ex = T_we[0, 3]
    # the stretch the cameras have seen and the map still holds (it drops what is beyond its radius)
    x0, x1 = max(2.0, ex - (a.radius - 6.0)), ex + 10.0
    print(f"drove {ex:.0f} m; {len(vm):,} voxels; scene: {len(sc['items'])} things, {len(sb.tiles)} ground tiles; "
          f"render {st['render']:.1f} s, fuse {st['fuse']:.1f} s, scene {st['scene'] / max(st['n_scene'], 1) * 1e3:.0f} ms "
          f"per rebuild; counts {sc['counts']}")
    # ---- voxel classes
    r = vm.region(T_we[:2, 3], a.radius)
    xyz, sem = r["xyz"].numpy(), r["sem"].numpy()
    near = (xyz[:, 0] > x0) & (xyz[:, 0] < x1)
    truth = world.semantic_at(xyz[near], tol=max(0.3, a.voxel * 1.5))
    got = sem[near]
    known = (truth > 0) & (got > 0)
    flat = {SEM["lane_marking"]: SEM["road"]}                       # paint is road at a voxel's resolution
    g2, t2 = np.vectorize(lambda v: flat.get(v, v))(got[known]), np.vectorize(lambda v: flat.get(v, v))(truth[known])
    acc = float(np.mean(g2 == t2))
    check(acc > (0.9 if not a.noise else 0.85), f"voxel classes: {acc * 100:.1f} % right ({known.sum():,} voxels with a "
          f"class and a true surface; {np.mean(got == 0) * 100:.1f} % without a class)")
    for name in ("road", "sidewalk", "building", "vegetation", "pole", "fence", "traffic_sign", "traffic_light"):
        k = SEM[name]
        m = t2 == k
        if m.sum() >= 20:
            print(f"       {name:14s} recall {np.mean(g2[m] == k) * 100:5.1f} % of {m.sum():6,} voxels")
    # ---- ground
    TM = 32 * a.cell
    cls_cells, pos = [], []
    for (tx, ty), tl in sb.tiles.items():
        iy, ix = np.nonzero(tl["cls"])
        cls_cells.append(tl["cls"][iy, ix])
        pos.append(np.stack([tx * TM + (ix + 0.5) * a.cell, ty * TM + (iy + 0.5) * a.cell], 1))
    cls_cells, pos = np.concatenate(cls_cells), np.concatenate(pos)
    sel = (pos[:, 0] > x0) & (pos[:, 0] < x1)
    ay = np.abs(pos[sel, 1])
    gc = cls_cells[sel]
    road_ok = np.mean(np.isin(gc[ay < 4.6], [SEM["road"], SEM["lane_marking"]]))
    side_ok = np.mean(gc[(ay > 5.4) & (ay < 8.6)] == SEM["sidewalk"])
    check(road_ok > 0.9 and side_ok > 0.85, f"street surface: road cells {road_ok * 100:.1f} % road, sidewalk cells "
          f"{side_ok * 100:.1f} % sidewalk ({sel.sum():,} cells)")
    mk = gc == SEM["lane_marking"]
    on_line = (np.abs(ay[mk]) < 0.5) | (np.abs(ay[mk] - 4.75) < 0.5)
    check(mk.sum() > 10 and np.mean(on_line) > 0.8, f"lane markings: {mk.sum()} cells, {np.mean(on_line) * 100:.0f} % "
          f"on the painted lines")
    # ---- things: every 2 s of the drive, what is around the car (from 30 m behind to 3 m ahead: seen by the
    # cameras, still in the map) is compared with the truth; the counts add up over the drive
    tally = {}
    fr_hit, fr_n, herr = 0, 0, []
    for ex_k, items in st["snaps"]:
        w0, w1 = max(2.0, ex_k - 30.0), ex_k + 3.0
        gt = world.static_entities(w0 - 3, w1 + 3)
        for kind, tol in (("pole", 1.5), ("traffic_sign", 1.5), ("traffic_light", 1.5), ("tree", 2.0)):
            g = [e for e in gt if e["kind"] == kind and abs(e["y"]) < 12]
            d = [it for it in items if it["kind"] == kind]
            tl = tally.setdefault(kind, dict(g=0, found=0, d=0, tp=0, err=[], false=[]))
            for e in g:
                if not w0 <= e["x"] <= w1:
                    continue
                tl["g"] += 1
                dist = [math.hypot(it["x"] - e["x"], it["y"] - e["y"]) for it in d]
                if dist and min(dist) < tol:
                    tl["found"] += 1
                    tl["err"].append(min(dist))
            for it in d:
                if not w0 <= it["x"] <= w1:
                    continue
                tl["d"] += 1
                if any(math.hypot(it["x"] - e["x"], it["y"] - e["y"]) < tol for e in g):
                    tl["tp"] += 1
                else:
                    tl["false"].append((round(it["x"], 1), round(it["y"], 1)))
        segs = [it for it in items if it["kind"] == "building"]
        for e in gt:
            if e["kind"] != "building" or e["x0"] < w0 or e["x1"] > w1:
                continue
            cover, hs = 0.0, []
            for sg in segs:
                ym = (sg["y0"] + sg["y1"]) / 2
                if abs(abs(ym) - FRONT_Y) > 1.0 or np.sign(ym) != np.sign(e["y"]):
                    continue
                lo, hi = sorted((sg["x0"], sg["x1"]))
                ov = max(0.0, min(hi, e["x1"]) - max(lo, e["x0"]))
                if ov > 0:
                    cover += ov
                    hs.append(sg["h"])
            fr_n += 1
            if cover > 0.5 * (e["x1"] - e["x0"]):
                fr_hit += 1
                herr.append(abs(max(hs) - e["h"]))
    for kind, need in (("pole", 0.8), ("traffic_sign", 0.75), ("traffic_light", 0.75), ("tree", 0.8)):
        tl = tally.get(kind, dict(g=0, found=0, d=0, tp=0, err=[], false=[]))
        rec = tl["found"] / max(tl["g"], 1)
        prec = tl["tp"] / tl["d"] if tl["d"] else 1.0
        check((tl["g"] == 0 or rec >= need) and prec >= 0.8,
              f"{kind:13s}: found {tl['found']}/{tl['g']}, precision {prec * 100:.0f} % of {tl['d']}, position error "
              f"{np.mean(tl['err']) if tl['err'] else float('nan'):.2f} m" +
              (f"; false at {tl['false'][:6]}" if tl["false"] else ""))
    check(fr_hit >= 0.8 * max(fr_n, 1), f"building fronts: {fr_hit}/{fr_n} found (half their length or more), "
          f"height error median {np.median(herr) if herr else float('nan'):.1f} m")
    if herr:
        check(np.median(herr) < 2.5, "building heights within 2.5 m (median; tall fronts are cut by the cameras' view)")
    stab = st["stable"] / max(st["total"], 1)
    check(stab > 0.9, f"identities kept between rebuilds: {stab * 100:.1f} % ({st['total']} checks)")
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
