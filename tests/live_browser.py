"""Open the live client (rt/live_client.html) in headless Chrome against rt/live.py on the synthetic street, check
that it receives and draws the map, and save a screenshot. Needs google-chrome / chromium and vendor/three
(scripts/fetch_vendor.sh) or internet access for the three.js CDN.

  python tests/live_browser.py [--seconds 14] [--out /tmp/live_view.png] [--view chase|top|free]
                               [--mode real|classes|scene] [--cams front,left,right] [--lang es]

With --mode classes or scene it also checks the semantic layer: chunks with classes, street tiles, scene things.
"""
import argparse
import asyncio
import base64
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_port(port, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return True
        except OSError:
            time.sleep(0.3)
    return False


async def cdp_session(dbg_port, url, seconds, shot, size):
    import aiohttp
    async with aiohttp.ClientSession() as s:
        for _ in range(50):
            try:
                async with s.get(f"http://127.0.0.1:{dbg_port}/json/list") as r:
                    pages = [t for t in await r.json() if t["type"] == "page"]
                if pages:
                    break
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(0.2)
        ws_url = pages[0]["webSocketDebuggerUrl"]
        logs, n = [], [0]
        async with s.ws_connect(ws_url, max_msg_size=1 << 28) as ws:
            async def call(method, **params):
                n[0] += 1
                mid = n[0]
                await ws.send_str(json.dumps({"id": mid, "method": method, "params": params}))
                while True:
                    m = json.loads((await ws.receive()).data)
                    if m.get("id") == mid:
                        return m.get("result", m.get("error"))
                    if m.get("method") == "Runtime.consoleAPICalled":
                        logs.append(" ".join(str(a.get("value", a.get("description", ""))) for a in m["params"]["args"]))
                    elif m.get("method") == "Runtime.exceptionThrown":
                        logs.append("EXCEPTION " + json.dumps(m["params"]["exceptionDetails"])[:400])
            await call("Runtime.enable")
            await call("Page.enable")
            await call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1, mobile=False)
            await call("Page.navigate", url=url)
            t_end = time.time() + seconds
            state = None
            while time.time() < t_end:
                await asyncio.sleep(1.0)
                r = await call("Runtime.evaluate", returnByValue=True, expression=(
                    "JSON.stringify(window.__live ? {ready:__live.ready, chunks:__live.chunks, points:__live.points,"
                    " frames:__live.frames, fps:__live.fps, errors:__live.errors, bytes:__live.bytes,"
                    " pr:__live.pixelRatio, status:document.getElementById('status').innerText, tiles:__live.tiles,"
                    " items:__live.items, mode:__live.mode, counts:__live.scene && __live.scene.counts,"
                    " legend:document.getElementById('legend').innerText} : null)"))
                state = json.loads(r["result"]["value"]) if r and "result" in r and r["result"].get("value") else None
            shot_r = await call("Page.captureScreenshot", format="png")
            with open(shot, "wb") as f:
                f.write(base64.b64decode(shot_r["data"]))
            return state, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=14)
    ap.add_argument("--out", default="/tmp/live_view.png")
    ap.add_argument("--view", default="chase")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--cams", default="front")
    ap.add_argument("--mode", default="real", help="real | classes | scene")
    ap.add_argument("--lang", default="", help="client language (es | en; default: the browser's)")
    ap.add_argument("--extra", default="", help="more rt/live.py arguments")
    a = ap.parse_args()
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        sys.exit("no Chrome / Chromium found")
    port, dport = free_port(), free_port()
    cmd = [sys.executable, os.path.join(ROOT, "rt", "live.py"), "--port", str(port), "--host", "127.0.0.1", "--preset", "cpu"]
    for i, c in enumerate(a.cams.split(",")):
        cmd += ["--cam", "synth" if i == 0 else f"synth:{c}"]
    cmd += a.extra.split()
    srv = subprocess.Popen(cmd, stdout=open("/tmp/live_browser_server.log", "w"), stderr=subprocess.STDOUT)
    prof = tempfile.mkdtemp(prefix="chrome_live_")
    size = tuple(int(v) for v in a.size.split("x"))
    br = None
    try:
        if not wait_port(port):
            sys.exit("server did not start: " + open("/tmp/live_browser_server.log").read()[-2000:])
        br = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={dport}", "--no-sandbox",
                               "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                               f"--user-data-dir={prof}", f"--window-size={size[0]},{size[1]}", "--mute-audio",
                               "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_port(dport, 30)
        url = f"http://127.0.0.1:{port}/?view={a.view}&mode={a.mode}" + (f"&lang={a.lang}" if a.lang else "")
        state, logs = asyncio.run(cdp_session(dport, url, a.seconds, a.out, size))
    finally:
        if br:
            br.terminate()
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(prof, ignore_errors=True)
    print(json.dumps(state, indent=1))
    bad = [l for l in logs if "EXCEPTION" in l or "rror" in l]
    for l in logs[-15:]:
        print("console:", l[:300])
    ok = bool(state and state["ready"] and state["chunks"] > 3 and state["points"] > 5000 and state["frames"] > 20
              and not state["errors"] and not bad)
    if a.mode in ("classes", "scene"):
        ok &= bool(state and state["mode"] == a.mode and state["tiles"] > 2 and state["items"] > 3)
    print(f"screenshot: {a.out}")
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
