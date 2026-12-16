# Reality View LIVE: real-time 3D from live cameras

The rest of this repository rebuilds *recorded* Argoverse 2 drives offline on a big GPU. The live mode builds the
3D street **while you drive**, from cameras on the car, on an embedded board (NVIDIA Jetson Orin), and shows it in
any browser on the same network: a phone or tablet on the dashboard, a laptop, or Chromium on the Jetson's own screen.

```
cameras ──► newest frame ──► undistort ──► depth (TensorRT) ──► scale from camera height ──► YOLO masks
 USB · CSI · RTSP · phone                                                     │
                                                                              ▼
 browser ◄── chunks of the map, car pose, vehicles, moving points ◄── GPU voxel map ◄── odometry (KLT + PnP)
 (WebGL, 60 fps, interpolated)                                         carve · fuse · prune     + tracker
```

**Status.** Everything here runs and is tested on a CPU with a synthetic street (ground-truth depth, labels and
poses; see [Tests](#tests)). The Jetson-specific pieces (TensorRT engines, GStreamer hardware decoding, CSI cameras)
follow NVIDIA's and Ultralytics' documented APIs for JetPack 6 but **have not been run on Jetson hardware for this
release**: expect to adjust a preset or a pipeline string on your board, and please report what you measure.

## Try it without a camera

```bash
pip install torch numpy opencv-python-headless scipy aiohttp      # CPU is fine for this
bash scripts/fetch_vendor.sh                                       # three.js served locally (or it uses the CDN)
python rt/live.py --cam synth                                      # add --cam synth:left --cam synth:right for a rig
```
Open `http://localhost:8810/`. The synthetic street has a lead car, oncoming traffic and a cyclist; the depth and
the segmentation are the renderer's ground truth, so this exercises odometry, mapping, tracking and streaming.

## On a Jetson in the car

**Hardware.** A Jetson Orin Nano / NX / AGX with JetPack 6.x; one or more cameras (below); 12 V power with a
proper DC-DC converter. To look at the view: a phone or tablet joined to the Jetson's Wi-Fi hotspot (or the same
hotspot as the Jetson), or a screen on the Jetson running Chromium in kiosk mode on `http://localhost:8810/`.

```bash
bash scripts/jetson_setup.sh          # clocks, PyTorch for JetPack 6, packages, three.js, TensorRT engines
python3 rt/live.py --cam 0 --cam-height 1.35 --hfov 100          # USB dashcam / webcam
```

`scripts/jetson_setup.sh` builds the TensorRT engines on the board itself (`tools/export_live_models.py`): an engine
only runs on the GPU and TensorRT version it was built for. `rt/live.py --depth auto` then finds
`weights/live/da2s_metric_<W>x<H>_fp16.plan` and `weights/live/yolo11*-seg.engine` by name.

**Measure the camera height** (road to lens, in metres) and pass it as `--cam-height` (or `cam_height` in a config):
monocular depth networks are biased in scale for a camera they were not trained on, and the depth is rescaled every
frame so the road plane sits exactly that far below the camera. Without it the map keeps the network's average scale.

## Cameras

| Camera | How |
|---|---|
| USB dashcam / webcam | `--cam 0` (or `/dev/video0`); MJPEG at 1280x720 by default; `--gst 1` decodes MJPEG on the Jetson's hardware |
| CSI camera (IMX219, IMX477, ...) | `--cam csi:0` (always through GStreamer / `nvarguscamerasrc`) |
| IP camera, Wi-Fi dashcam, OBS | `--cam rtsp://...` (`--gst 1` for hardware H.264 / H.265 decoding); reconnects when the stream drops |
| Phone | `--cam phone --https 1`, then open `https://<server>:8810/cam` on the phone, landscape, and press Start |
| Video file | `--cam drive.mp4`: played in real time, looped (a recorded drive replayed as if live) |
| Several cameras | `--config configs/live/rig_3cam.json`: per camera source, calibration and mount; the first one drives the odometry |

Every source keeps **only its newest frame** on its own thread (which also drains the driver's buffer, the usual cause
of seconds of lag with USB and RTSP cameras): when the pipeline is busy, frames are skipped, never queued.

**Calibration.** Print a checkerboard and run
`python tools/calibrate_camera.py --source 0 --board 9x6 --square 0.025 --out configs/live/calib_front.json`
(`--fisheye` for lenses wider than ~120 degrees). Uncalibrated cameras get a field-of-view guess (`--hfov`) and no
undistortion: wide dashcams bend straight walls without it. `out_hfov` in a config narrows a very wide lens to what
the depth network handles well.

**Mounting.** A single front camera needs no mount description: the road plane in the first frames gives its height
and tilt. For several cameras, give each one `mount: {x, y, z, yaw, pitch, roll}` in metres and degrees in the car's
frame (x forward, y left, z up, origin on the road below the rear axle; yaw to the left, pitch down). The phone page
needs HTTPS (browsers only give a page the camera over HTTPS): `--https 1` makes a self-signed certificate that the
phone asks to accept once.

## How it works

**Two threads, bounded latency.** *Perception* takes the newest frame of every camera, undistorts and resizes it on
the CPU (OpenCV maps, a few ms), runs one batched depth pass for all cameras, cleans the depth and fixes its scale,
and runs YOLO. *Geometry* runs the odometry, fuses all cameras into the map and tracks vehicles. A one-slot queue
between them lets the GPU work on frame *n+1* while the CPU finishes frame *n*; at most two frames are in flight.

**Depth.** Depth Anything V2 Small, the outdoor metric model (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`,
25 M parameters), exported to ONNX and built as a TensorRT FP16 engine with a dynamic batch (one image per camera).
Published Jetson numbers for this class of model are in the 25-45 ms per frame range with TensorRT on Orin NX / AGX
([Depth Anything on a Jetson Orin](https://seer.ufrgs.br/index.php/rita/article/download/150996/99006/700202),
[Depth Anything 3 Small with TensorRT on an Orin NX](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364)).
The ONNX export is checked against PyTorch (max difference 8e-6 m). Depth edges are cleaned with a second-difference
test: a step between two surfaces is removed (no streaks between a car and the wall behind it), a slanted surface
(the road ahead changes ~7 % per image row at 20 m) stays. Other backends: ONNX Runtime, PyTorch FP16 (`hf`), the
offline pipeline's Depth Pro 2 for desktop GPUs, and ground truth for the synthetic street.

**Moving things.** YOLO11-seg (TensorRT) masks people, bicycles, cars, motorcycles, buses and trucks, with their class
(see `rv/segment.py`). Masked pixels never enter the map; they become per-frame moving points, and the online
tracker (`rv/live/tracker.py`) turns vehicle clusters into template models: YOLO's class picks car / truck / bus /
two-wheeler, the size the model within it. Parked cars stay drawn for a while after the cameras pass them. With
`seg_every` > 1 (Orin Nano), masks are reused for a frame and grown to cover the motion.

**Odometry** (`rv/live/odometry.py`). Keyframe RGB-D odometry: features get their 3D position once, from the
keyframe's depth; each frame tracks them on (pyramidal Lucas-Kanade, forward-backward checked) and solves its pose
against those same 3D points (PnP + RANSAC + Levenberg-Marquardt), so errors do not pile up frame by frame. A
constant-velocity prediction seeds the optical flow; at start-up or after a failure ORB descriptors bootstrap the
motion; solutions that would change the car's speed by more than ~8 m/s between two frames are rejected (repeated
texture matched one period off); a car standing still is held exactly still. Each frame the road plane under the
car is fitted (RANSAC + SVD): its distance gives the **depth scale**, its normal **levels** pitch and roll
(rotating about the car's current position, so nothing jumps). Secondary cameras are placed at their own capture
time from the car's velocity (at 30 m/s, 50 ms of camera offset is 1.5 m).

**Map** (`rv/live/voxelmap.py`). A voxel map on the GPU in 64x64x64-voxel chunks; keys are chunk-major, so a chunk
is a contiguous range of a sorted array. Per frame: voxels a camera now sees *through* lose evidence (whatever moved
away fades out); the frame's points are averaged per voxel and blended in with a capped weight (near observations
count more); new voxels go to a small sorted table merged now and then (per-frame cost grows with the frame, not
the map); every half second, carved-out and never-confirmed voxels and everything beyond the radius are dropped.
A voxel is shown after two sightings (one for far surfaces, which are too sparsely sampled to be hit twice).

**Streaming** (`rt/live.py`, `Hub`). Chunks go to each browser as 9 bytes per point (uint16 millimetres inside the
chunk + RGB), new ones first, measured from a point 15 m ahead of the car; chunks the browser already has are
refreshed at most every ~0.4 s (less often when far or behind), coarser (2x, 4x voxels) when far, within a byte
budget per viewer; payloads are built once per chunk version and shared between viewers. The car pose, vehicles,
moving points and timing come with every frame.

**Client** (`rt/live_client.html`). three.js; the map as point sprites sized by their voxel and distance, eye-dome
lighting (outlines at depth steps), fog, a ground disc in the road's colour, the car (`assets/car.glb`), vehicle
models, the predicted path. The car pose is interpolated ~1.5 frames behind the newest one, so the view moves
smoothly at the screen's frame rate whatever the reconstruction rate; the render resolution drops when the frame
rate falls below 40 fps and comes back when there is room. Touch: drag to orbit, pinch to zoom, double-tap to reset.

**Recording.** `--record DIR` saves the drive as a scene bundle (same format as `run.py --bundle`):
`tools/track_objects.py`, `tools/export_web3d.py` and `viewer/viewer3d.html` work on it, and `tools/train_gs.py` can
train a splat map from it later.

## Presets

`--preset auto` picks by hardware; every value can be overridden on the command line.

| Preset | Depth input | Voxel | Map radius | YOLO | Notes |
|---|---|---|---|---|---|
| `orin-nano` | 392x224 | 0.15 m | 60 m | yolo11n-seg, every 2nd frame | every 2nd depth pixel, carve every 2nd frame |
| `orin-nx` | 518x294 | 0.12 m | 70 m | yolo11n-seg | every 2nd depth pixel |
| `orin-agx` | 518x294 | 0.10 m | 80 m | yolo11s-seg | every depth pixel |
| `desktop` | 728x406 | 0.08 m | 90 m | yolo11m-seg | NVIDIA desktop / laptop GPU |
| `cpu` | 266x154 | 0.20 m | 50 m | none | testing only |

Keep the reconstruction at **10 Hz or more** (the status panel shows it). The odometry is tested down to 4-5 Hz at
city speed (8 m/s); at highway speed the same displacement per frame comes at 3x the frame rate.

## Tests

| Test | What it checks | Result on this release (2-core CPU, no GPU) |
|---|---|---|
| `python tests/live_synth.py` | server + WebSocket client on the synthetic street, 15 s | 10 Hz, ~55 ms capture-to-send; odometry 1.6-1.9 m off after ~118 m; map points within 25 m of the car 0.13-0.17 m (median) from the true surfaces; lead car, oncoming car + truck, cyclist tracked |
| `python tests/live_synth.py --cams front,left,right` | three cameras, motion compensation | map within 25 m: 0.10 m median (the CPU also renders the three cameras: 7.6 Hz) |
| `python tests/live_synth.py --bias 1.12 --noise 0.02` | depth 12 % too far + 2 % noise, camera height known | the scale settles at 0.888 (ideal 0.893); map within 25 m 0.13 m median |
| `python tests/live_ingest.py [--https 1]` | phone path: JPEG frames over `/ws/ingest`, decode, depth pass, HTTPS | passes (untrained network: plumbing only) |
| `python tests/live_browser.py` | the client in headless Chrome against the server | draws the map, car, vehicles; screenshot saved |
| `python tools/export_live_models.py depth --random` | ONNX export of the depth network | matches PyTorch to 8e-6 m |

The odometry's own numbers on the synthetic street (ground-truth depth, 10 Hz): 0.23 degrees and 0.33 m of error
per 3 s / 24 m window, ~1.3 % along-track over 90-120 m. With a real depth network the depth error dominates: expect
the map to be locally consistent (what the view needs), not globally (there is no loop closure).

## Protocol (for other clients)

WebSocket `/ws/view`. Text messages are JSON: `hello` (voxel, chunk size, radius, cameras), then one `frame` per
processed frame (`T`: the car pose as a row-major 3x4 matrix, `speed`, `yaw_rate`, `tracks`, `road` colour, `ms`
stage timings, `latency_ms`, camera status). Binary messages, little-endian:

| Type byte | Layout |
|---|---|
| 1 chunk | `u8 type, u8 lod, u16 0, i32 cx, cy, cz, u32 n, f32 point size` + n x 3 `u16` mm from the chunk origin (`c * chunk size`) + n x 3 `u8` RGB |
| 2 remove | `u8 type, u8 0, u16 0, i32 cx, cy, cz` |
| 3 moving points | `u8 type, u8 0, u16 0, u32 n, f32 ox, oy, oz` + n x 3 `i16` cm from the origin + n x 3 `u8` RGB |
| 4 camera preview | `u8 type, u8 0, u16 0` + JPEG |

The client may send `{"type": "preview", "on": true}`, `{"type": "reset"}` (clear the map) and `{"type": "resend"}`.
Phones push frames to `/ws/ingest/<name>`: an 8-byte float64 timestamp followed by the JPEG. `/api/state` returns the
latest status as JSON.

## Limitations

- **Not run on Jetson hardware for this release** (see Status). The TensorRT, GStreamer and CSI paths are written to
  the documented JetPack 6 APIs; the presets' numbers are starting points.
- **Map quality follows the depth network.** Monocular depth is noisy beyond ~30 m and at night, in rain and on
  reflective or textureless surfaces; the map uses up to 25-45 m (per preset).
- **Odometry drifts** (no loop closure, no IMU or GPS): the map is locally consistent around the car, and old parts
  are dropped beyond the radius. The camera-height scale assumes the road under the car is locally flat.
- **Repeated texture at low frame rates** can still fool the odometry at start-up (the synthetic street's windows
  repeat every 3 m: 3 Hz at 8 m/s fails there).
- Traffic lights and signs are not modelled; parked cars are kept only while the tracker has seen them recently.
- Licences: Depth Anything V2 *Small* is Apache-2.0 (the Base / Large models are CC BY-NC 4.0); the metric
  checkpoint's model card does not state a licence, so check it before any commercial use. YOLO11 / Ultralytics is
  AGPL-3.0. three.js is MIT.
