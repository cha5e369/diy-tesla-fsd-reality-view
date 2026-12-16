"""Plumbing test of the phone-camera path: a client pushes JPEG frames to /ws/ingest/phone the way rt/cam.html does
(8-byte timestamp + JPEG), another watches /ws/view. The depth network runs with random weights (--depth hf-random:
no download), so this checks ingest, decoding, rectification, the depth pass and publishing - not map quality.
With --https 1 it also checks the self-signed certificate path (needs openssl).

  python tests/live_ingest.py [--seconds 8] [--https 1]
"""
import argparse
import asyncio
import json
import os
import signal
import socket
import ssl
import struct
import subprocess
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rv.live.camera import mount_to_T  # noqa: E402
from rv.live.synthetic import SyntheticSource, SyntheticWorld  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def run(port, seconds, scheme):
    import aiohttp
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE                # self-signed
    src = SyntheticSource("phone", SyntheticWorld(), mount_to_T(x=1.9, z=1.4, pitch=4), hfov=68, size=(640, 360))
    frames, errors, acks = [], [], []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=ctx)) as s:
        async with s.ws_connect(f"{scheme}://127.0.0.1:{port}/ws/ingest/phone") as cam, \
                s.ws_connect(f"{scheme}://127.0.0.1:{port}/ws/view", max_msg_size=1 << 26) as view:
            async def push():
                t0 = time.time()
                k = 0
                while time.time() - t0 < seconds:
                    rgb, _, _, _ = src.render_at(k / 10)
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    await cam.send_bytes(struct.pack("<d", time.time() * 1e3) + jpg.tobytes())
                    k += 1
                    await asyncio.sleep(0.1)

            async def listen_cam():
                async for m in cam:
                    if m.type == aiohttp.WSMsgType.TEXT:
                        acks.append(json.loads(m.data))

            async def watch():
                t_end = time.time() + seconds + 2
                while time.time() < t_end:
                    try:
                        m = await asyncio.wait_for(view.receive(), 1.0)
                    except asyncio.TimeoutError:
                        continue
                    if m.type == aiohttp.WSMsgType.TEXT:
                        d = json.loads(m.data)
                        if d["type"] == "frame":
                            frames.append(d)
                            if d.get("error"):
                                errors.append(d["error"])
            lc = asyncio.ensure_future(listen_cam())
            await asyncio.gather(push(), watch())
            lc.cancel()
    return frames, errors, acks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--https", type=int, default=0)
    a = ap.parse_args()
    port = free_port()
    cmd = [sys.executable, os.path.join(ROOT, "rt", "live.py"), "--port", str(port), "--host", "127.0.0.1",
           "--preset", "cpu", "--cam", "phone", "--depth", "hf-random", "--seg", "none", "--depth-size", "266x154",
           "--https", str(a.https)]
    srv = subprocess.Popen(cmd, stdout=open("/tmp/live_ingest_server.log", "w"), stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.3)
        frames, errors, acks = asyncio.run(run(port, a.seconds, "https" if a.https else "http"))
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
    log = open("/tmp/live_ingest_server.log").read()
    cams = frames[-1]["cams"][0] if frames else {}
    print(f"frame messages {len(frames)}, last status {frames[-1]['status'] if frames else None!r}, phone camera "
          f"{cams.get('fps_in')} fps in, {cams.get('frames')} frames; acks {acks[:1]}; errors {errors[:3]}")
    print("stages:", frames[-1]["ms"] if frames else None)
    ok = len(frames) >= 10 and cams.get("frames", 0) >= 3 * a.seconds and not errors and "Traceback" not in log
    if not ok:
        print(log[-3000:])
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
