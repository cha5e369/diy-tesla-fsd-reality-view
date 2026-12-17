"""End-to-end test of the semantic layer: rt/live.py on the synthetic street (true depth and classes, or classes
corrupted like a network's with --noise), a WebSocket client receives what the browser would - chunks with their
classes, street tiles, scene messages - and checks them against the street's truth (rv/live/synthetic.py), in the
world frame through the pose alignment the server reports (so the odometry's drift does not count).

  python tests/live_semantic.py [--seconds 25] [--cams front,left,right] [--noise 0.15]

Checks: classes on the map points near the car; the street surface (road / sidewalk / lane markings) from the tiles;
poles, traffic signs, traffic lights, trees and building fronts in the scene messages; identities kept between
scene messages; the scene's rebuild time.
"""
import argparse
import asyncio
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rv.live.semantics import SEM, SEM_NAMES  # noqa: E402
from rv.live.synthetic import FRONT_Y, SyntheticWorld  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def client(port, seconds, out):
    import aiohttp
    chunks, tiles, frames, scenes = {}, {}, [], []
    hello = None
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"http://127.0.0.1:{port}/ws/view", max_msg_size=1 << 26) as ws:
            await ws.send_str(json.dumps({"type": "hello"}))
            t_end = time.time() + seconds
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
                        frames.append(m)
                    elif m["type"] == "scene":
                        scenes.append((m, frames[-1] if frames else None))
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    b = msg.data
                    if b[0] == 1:
                        _, lod, flags, cx, cy, cz, n, vs = struct.unpack_from("<BBHiiiIf", b, 0)
                        q = np.frombuffer(b, "<u2", n * 3, 24).reshape(n, 3)
                        sm = np.frombuffer(b, np.uint8, n, 24 + n * 9) if flags & 1 else None
                        chunks[(cx, cy, cz)] = (q.copy(), None if sm is None else sm.copy())
                    elif b[0] == 2:
                        _, _, _, cx, cy, cz = struct.unpack_from("<BBHiii", b, 0)
                        chunks.pop((cx, cy, cz), None)
                    elif b[0] == 5:
                        _, _, T, tx, ty, cell = struct.unpack_from("<BBHiif", b, 0)
                        cls = np.frombuffer(b, np.uint8, T * T, 16).reshape(T, T)
                        tiles[(tx, ty)] = (T, cell, cls.copy())
                    elif b[0] == 6:
                        _, _, _, tx, ty = struct.unpack_from("<BBHii", b, 0)
                        tiles.pop((tx, ty), None)
                else:
                    break
    out.update(chunks=chunks, tiles=tiles, frames=frames, scenes=scenes, hello=hello)


def align(fr):
    A = np.array(fr["gt_align"]).reshape(3, 4)
    return lambda P: P @ A[:, :3].T + A[:, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--cams", default="front,left,right")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=7.0)
    ap.add_argument("--extra", default="", help="more rt/live.py arguments")
    a = ap.parse_args()
    port = free_port()
    cmd = [sys.executable, os.path.join(ROOT, "rt", "live.py"), "--port", str(port), "--host", "127.0.0.1",
           "--preset", "cpu", "--synth-speed", str(a.speed), "--max-kbps", "100000"]
    for i, c in enumerate(a.cams.split(",")):
        cmd += ["--cam", "synth" if i == 0 else f"synth:{c}"]
    if a.noise:
        cmd += ["--sem-noise", str(a.noise)]
    cmd += a.extra.split()
    logf = open("/tmp/live_semantic_server.log", "w")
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

    world = SyntheticWorld()
    h = out["hello"]
    check(h is not None and h.get("sem") and h.get("scene") and h.get("classes") == list(SEM_NAMES),
          f"hello announces classes and the scene ({h and len(h.get('classes', []))} classes)")
    fr = [f for f in out["frames"] if f.get("T") and f.get("gt_align")]
    check(len(fr) > 20, f"{len(fr)} frames with a pose; classes from {fr[-1]['sem_cams'] if fr else None}")
    if not fr:
        print("FAILED")
        sys.exit(1)
    last = fr[-1]
    to_world = align(last)
    ego = to_world(np.array(last["T"]).reshape(3, 4)[:, 3][None])[0]
    # ---- classes on the map points within 25 m of the car (built with the recent poses)
    chunk = h["chunk"]
    P, S = [], []
    for (cx, cy, cz), (q, sm) in out["chunks"].items():
        if sm is None:
            continue
        P.append(q.astype(np.float64) / 1000 + np.array([cx, cy, cz]) * chunk)
        S.append(sm)
    P, S = to_world(np.concatenate(P)), np.concatenate(S)
    near = np.linalg.norm(P[:, :2] - ego[:2], axis=1) < 25.0
    truth = world.semantic_at(P[near], tol=0.45)
    got = S[near]
    known = (truth > 0) & (got > 0)
    paint = lambda v: np.where(v == SEM["lane_marking"], SEM["road"], v)       # noqa: E731
    acc = float(np.mean(paint(got[known]) == paint(truth[known])))
    check(acc > (0.9 if not a.noise else 0.85), f"map point classes within 25 m: {acc * 100:.1f} % right "
          f"({known.sum():,} points; {np.mean(got == 0) * 100:.1f} % without a class)")
    per = {SEM_NAMES[k]: f"{np.mean(paint(got[known])[paint(truth[known]) == k] == k) * 100:.0f} %"
           for k in np.unique(paint(truth[known])) if np.sum(paint(truth[known]) == k) > 30}
    print(f"       recall by class: {per}")
    # ---- street surface from the tiles
    pos, cls = [], []
    for (tx, ty), (T, cell, c) in out["tiles"].items():
        iy, ix = np.nonzero(c)
        pos.append(np.stack([tx * T * cell + (ix + 0.5) * cell, ty * T * cell + (iy + 0.5) * cell, np.zeros(len(ix))], 1))
        cls.append(c[iy, ix])
    if pos:
        pos, cls = to_world(np.concatenate(pos)), np.concatenate(cls)
        sel = np.linalg.norm(pos[:, :2] - ego[:2], axis=1) < 25.0
        ay = np.abs(pos[sel, 1])
        road_ok = np.mean(np.isin(cls[sel][ay < 4.4], [SEM["road"], SEM["lane_marking"]]))
        side_ok = np.mean(cls[sel][(ay > 5.6) & (ay < 8.4)] == SEM["sidewalk"])
        mk = cls[sel] == SEM["lane_marking"]
        on_line = np.mean((ay[mk] < 0.6) | (np.abs(ay[mk] - 4.75) < 0.6)) if mk.any() else 0.0
        check(road_ok > 0.85 and side_ok > 0.8, f"street tiles: {len(out['tiles'])} tiles; near the car road cells "
              f"{road_ok * 100:.0f} % road, sidewalk cells {side_ok * 100:.0f} % sidewalk")
        check(mk.sum() >= 5 and on_line > 0.7, f"lane markings: {mk.sum()} cells, {on_line * 100:.0f} % on the lines")
    else:
        check(False, "no street tiles")
    # ---- scene things, from every scene message after the first 8 s, around the car then
    tally, fronts, stable, total, prev = {}, [0, 0], 0, 0, {}
    for sc, f in out["scenes"]:
        if f is None or not f.get("gt_align") or f["t"] - fr[0]["t"] < 8.0:
            continue
        tw = align(f)
        ex = tw(np.array(f["T"]).reshape(3, 4)[:, 3][None])[0]
        w0, w1 = ex[0] - 25.0, ex[0] + 3.0
        gt = world.static_entities(w0 - 3, w1 + 3)
        ids = {}
        for it in sc["items"]:
            if "x" in it:
                p = tw(np.array([[it["x"], it["y"], it.get("z", 0.0)]]))[0]
                ids[it["id"]] = (it["kind"], p)
        for kind, tol in (("pole", 1.8), ("traffic_sign", 1.8), ("traffic_light", 1.8), ("tree", 2.3)):
            tl = tally.setdefault(kind, [0, 0, 0, 0])
            g = [e for e in gt if e["kind"] == kind and w0 <= e["x"] <= w1]
            d = [p for k, p in ids.values() if k == kind and w0 <= p[0] <= w1]
            tl[0] += len(g)
            tl[1] += sum(1 for e in g if any(math.hypot(p[0] - e["x"], p[1] - e["y"]) < tol for p in d))
            tl[2] += len(d)
            tl[3] += sum(1 for p in d if any(math.hypot(p[0] - e["x"], p[1] - e["y"]) < tol for e in g))
        segs = []
        for it in sc["items"]:
            if it["kind"] == "building":
                q = tw(np.array([[it["x0"], it["y0"], 0.0], [it["x1"], it["y1"], 0.0]]))
                segs.append(q)
        for e in gt:
            if e["kind"] != "building" or e["x0"] < w0 or e["x1"] > w1:
                continue
            cover = 0.0
            for q in segs:
                ym = q[:, 1].mean()
                if abs(abs(ym) - FRONT_Y) < 1.2 and np.sign(ym) == np.sign(e["y"]):
                    lo, hi = sorted(q[:, 0])
                    cover += max(0.0, min(hi, e["x1"]) - max(lo, e["x0"]))
            fronts[0] += 1
            fronts[1] += cover > 0.5 * (e["x1"] - e["x0"])
        for iid, (k, p) in prev.items():
            if np.linalg.norm(p[:2] - ex[:2]) < 30:
                total += 1
                stable += iid in ids
        prev = ids
    for kind, need in (("pole", 0.75), ("traffic_sign", 0.7), ("traffic_light", 0.7), ("tree", 0.75)):
        g, found, d, tp = tally.get(kind, [0, 0, 0, 0])
        check((g == 0 or found / g >= need) and (d == 0 or tp / d >= 0.8),
              f"{kind:13s}: found {found}/{g}, {tp}/{d} reported are real")
    check(fronts[0] == 0 or fronts[1] >= 0.75 * fronts[0], f"building fronts: {fronts[1]}/{fronts[0]} found")
    check(total == 0 or stable / total > 0.9, f"identities kept between scene messages: "
          f"{stable / max(total, 1) * 100:.1f} % ({total} checks)")
    ms = [sc["ms"] for sc, _ in out["scenes"]]
    check(len(ms) > 10, f"{len(ms)} scene messages, rebuild {np.median(ms) if ms else 0:.0f} ms (median, CPU), "
          f"last counts {out['scenes'][-1][0]['counts'] if out['scenes'] else None}")
    if not ok:
        print(open("/tmp/live_semantic_server.log").read()[-3000:])
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
