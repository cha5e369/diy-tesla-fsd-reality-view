"""End-to-end test of the live mode without cameras, models or a GPU: rt/live.py runs on the synthetic street
(ground-truth depth and labels), a WebSocket client receives what the browser would and checks it.

  python tests/live_synth.py [--seconds 20] [--cams front,left,right] [--bias 1.12 --noise 0.02] [--keep-log]

Checks: frames arrive and the car moves at the synthetic speed; odometry drift against the true pose; the map points
decoded from the chunk stream lie on the true surfaces of the synthetic street (the map's shape: after a small rigid
fit of the points near the car to the street - heading within 2 degrees, offset within 0.6 m - so a heading error
of the last pose, which the odometry check already covers, does not count twice; the figure at the last pose is
reported as well); the moving vehicles come as tracks of the right kind; the latency and stage times are reported.
"""
import argparse
import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def local_fit(P, ego, dist, max_yaw=np.radians(2.0), max_off=0.6):
    """Small rigid fit (heading about the car, offset) of the points P to the true surfaces: -> (yaw, offset, fitted
    points). A truncated mean distance is minimised (Nelder-Mead) on a sample of the points."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    S = P[rng.choice(len(P), min(3000, len(P)), replace=False)]

    def tf(x, Q):
        c, s_ = np.cos(x[0]), np.sin(x[0])
        q = Q - ego
        return np.c_[c * q[:, 0] - s_ * q[:, 1], s_ * q[:, 0] + c * q[:, 1], q[:, 2]] + ego + x[1:4]

    def loss(x):
        if abs(x[0]) > max_yaw or np.linalg.norm(x[1:4]) > max_off:
            return 1.0
        return float(np.mean(np.minimum(dist(tf(x, S)), 0.5)))
    simplex = np.array([[0, 0, 0, 0], [0.01, 0, 0, 0], [0, 0.2, 0, 0], [0, 0, 0.2, 0], [0, 0, 0, 0.1]], float)
    r = minimize(loss, np.zeros(4), method="Nelder-Mead", options=dict(initial_simplex=simplex, maxiter=400,
                                                                       xatol=1e-4, fatol=1e-6))
    x = r.x if r.fun < loss(np.zeros(4)) else np.zeros(4)
    return x[0], x[1:4], tf(x, P)


def surface_distance(p):
    """Distance from points (N, 3) to the nearest static surface of rv/live/synthetic.py's street (road, sidewalks,
    building fronts, alley fences, the row behind, parked cars, poles, trees, signs, traffic lights)."""
    sys.path.insert(0, ROOT)
    from rv.live.synthetic import SyntheticWorld
    return SyntheticWorld().surface_distance(p)


async def client(port, seconds, out):
    import aiohttp
    chunks, frames, dyn_n, nbytes = {}, [], [], 0
    hello = None
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"http://127.0.0.1:{port}/ws/view", max_msg_size=1 << 26) as ws:
            await ws.send_str(json.dumps({"type": "hello", "preview": True}))
            t_end = time.time() + seconds
            previews = 0
            while time.time() < t_end:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if m["type"] == "hello":
                        hello = m
                    elif m["type"] == "frame":
                        m["rx"] = time.time()
                        frames.append(m)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    b = msg.data
                    nbytes += len(b)
                    kind = b[0]
                    if kind == 1:
                        _, lod, _, cx, cy, cz, n, vs = struct.unpack_from("<BBHiiiIf", b, 0)
                        q = np.frombuffer(b, "<u2", n * 3, 24).reshape(n, 3)
                        c = np.frombuffer(b, np.uint8, n * 3, 24 + n * 6).reshape(n, 3)
                        chunks[(cx, cy, cz)] = (lod, vs, q.copy(), c.copy())
                    elif kind == 2:
                        _, _, _, cx, cy, cz = struct.unpack_from("<BBHiii", b, 0)
                        chunks.pop((cx, cy, cz), None)
                    elif kind == 3:
                        n = struct.unpack_from("<I", b, 4)[0]
                        dyn_n.append(n)
                    elif kind == 4:
                        previews += 1
                else:
                    break
    out.update(chunks=chunks, frames=frames, dyn=dyn_n, bytes=nbytes, hello=hello, previews=previews)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--cams", default="front")
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--extra", default="", help="more rt/live.py arguments")
    ap.add_argument("--keep-log", action="store_true")
    a = ap.parse_args()
    port = free_port()
    cmd = [sys.executable, os.path.join(ROOT, "rt", "live.py"), "--port", str(port), "--host", "127.0.0.1",
           "--preset", "cpu", "--synth-speed", str(a.speed)]
    for i, c in enumerate(a.cams.split(",")):
        cmd += ["--cam", "synth" if i == 0 else f"synth:{c}"]
    if a.bias:
        cmd += ["--synth-bias", str(a.bias), "--synth-noise", str(a.noise), "--cam-height", "1.4"]
    cmd += a.extra.split()
    logf = open("/tmp/live_synth_server.log", "w")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 60:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.3)
        out = {}
        asyncio.run(client(port, a.seconds, out))
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg)
        ok &= bool(cond)

    fr = [f for f in out["frames"] if f.get("T")]
    check(out["hello"] is not None, f"hello: voxel {out['hello'] and out['hello']['voxel']} m, chunk "
                                    f"{out['hello'] and round(out['hello']['chunk'], 2)} m")
    check(len(fr) > 10, f"{len(out['frames'])} frame messages, {len(fr)} with a pose")
    if len(fr) > 10:
        span = fr[-1]["t"] - fr[0]["t"]
        fps = (len(fr) - 1) / max(span, 1e-6)
        p0, p1 = np.array(fr[0]["T"]).reshape(3, 4)[:, 3], np.array(fr[-1]["T"]).reshape(3, 4)[:, 3]
        dist = float(np.linalg.norm(p1[:2] - p0[:2]))
        check(fps > 4, f"{fps:.1f} processed frames/s")
        check(abs(dist / span - a.speed) < 0.15 * a.speed, f"moved {dist:.1f} m in {span:.1f} s ({dist / span:.2f} m/s, "
                                                           f"synthetic {a.speed:.1f})")
        err = fr[-1].get("gt_err_m")
        check(err is not None and err < 0.04 * max(dist, 1) + 0.3, f"odometry error vs truth {err} m after {dist:.0f} m")
        lat = np.median([f["latency_ms"] for f in fr])
        check(lat < 1000, f"median capture-to-send latency {lat:.0f} ms (stages: {fr[-1]['ms']})")
        sc = fr[-1]["scale"]
        if a.bias:
            check(abs(sc * a.bias - 1) < 0.03, f"depth scale {sc:.3f} (ideal {1 / a.bias:.3f})")
        kinds = {}
        for f in fr:
            for t in f["tracks"]:
                kinds.setdefault(t["id"], t["type"])
        check(len(kinds) >= 2, f"tracked vehicles: {sorted(kinds.values())}")
        check(any(k == "bicycle" for k in kinds.values()), "the cyclist is tracked as a bicycle")
    pts = []
    chunk = out["hello"]["chunk"] if out["hello"] else 1.0
    for (cx, cy, cz), (lod, vs, q, c) in out["chunks"].items():
        pts.append(q.astype(np.float64) / 1000 + np.array([cx, cy, cz]) * chunk)
    n_pts = sum(len(p) for p in pts)
    check(n_pts > 5000, f"{len(out['chunks'])} chunks, {n_pts:,} map points received ({out['bytes'] / 1e6:.1f} MB)")
    if pts:
        P = np.concatenate(pts)
        al = next((f["gt_align"] for f in reversed(fr) if f.get("gt_align")), None)
        if al is not None:                 # map frame -> the synthetic world, at the last pose (the map near the car
            # was built with the recent poses, so the odometry's accumulated drift does not count here)
            A = np.array(al).reshape(3, 4)
            P = P @ A[:, :3].T + A[:, 3]
        d = surface_distance(P)
        ego = np.array(fr[-1]["T"]).reshape(3, 4)[:, 3]
        if al is not None:
            ego = A[:, :3] @ ego + A[:, 3]
        close = np.linalg.norm(P[:, :2] - ego[:2], axis=1) < 25.0        # built in the last ~3 s of poses
        dc = d[close]
        print(f"       at the last pose: map points within 25 m {np.median(dc):.3f} m from the true surfaces (median)")
        yaw, off, Pf = local_fit(P[close], ego, surface_distance)
        df = surface_distance(Pf)
        # the map's shape near the car; a frame or scale mistake, ghosting or smearing give decimetres to metres
        check(np.median(df) < 0.15, f"map points within 25 m on true surfaces: median {np.median(df):.3f} m, "
              f"{np.mean(df < 0.25) * 100:.0f} % within 0.25 m (after fitting the heading by {np.degrees(yaw):+.2f} deg, "
              f"offset {np.round(off, 2).tolist()} m)")
        print(f"       all {len(d):,} points (up to the radius, older poses): median {np.median(d):.3f} m - the "
              f"odometry drift over the map's length")
    check(len(out["dyn"]) > 5, f"moving-point messages: {len(out['dyn'])}, median {int(np.median(out['dyn'] or [0]))} pts")
    check(out["previews"] > 0, f"camera previews: {out['previews']}")
    if not ok or a.keep_log:
        print(open("/tmp/live_synth_server.log").read()[-3000:])
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
