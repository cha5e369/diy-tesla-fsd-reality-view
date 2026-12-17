# Reality View LIVE: real-time 3D from live cameras

The rest of this repository rebuilds *recorded* Argoverse 2 drives offline on a big GPU. The live mode builds the
3D street **while you drive**, from cameras on the car, on an embedded board (NVIDIA Jetson Orin), and shows it in
any browser on the same network: a phone or tablet on the dashboard, a laptop, or Chromium on the Jetson's own screen.
It also knows **what** it sees: every camera's pixels get a class, the classes go into the 3D map, and the map is
turned, a few times a second, into a structured scene: the street surface with its lane markings and sidewalks,
building fronts with their height, walls and fences, poles, traffic signs and traffic lights, trees and bushes, each
with a stable identity, next to the tracked vehicles and the people.

```
cameras, video files, ──► newest frame ──► undistort ──► depth (TensorRT) ──► scale from camera height ──► YOLO masks
recorded drives            (one clock per recording)                                                       │
                                                                     semantic classes (SegFormer) ◄────────┘
                                                                     sky out · lane markings · moving classes
                                                                                    │
 browser ◄── map chunks (with classes), street tiles, scene things,  ◄── GPU voxel map ◄── odometry (KLT + PnP)
 (WebGL: real colours / classes / scene)   car pose, vehicles, points     class vote per voxel   + road levelling
                                                                          scene builder          + ground anchor
                                                                                                 + tracker
```

**Status.** Everything here runs and is tested on a CPU with a synthetic street (ground-truth depth, classes and
poses; see [Tests](#tests)). The Jetson-specific pieces (TensorRT engines, GStreamer hardware decoding, CSI cameras)
follow NVIDIA's and Ultralytics' documented APIs for JetPack 6 but **have not been run on Jetson hardware for this
release**: expect to adjust a preset or a pipeline string on your board, and please report what you measure. The
semantic network's code path (SegFormer through PyTorch, ONNX Runtime and the ONNX export) is tested with an
untrained network of the same architecture: the trained Cityscapes weights download on first use (Hugging Face) or
when the engine is built (`scripts/jetson_setup.sh`), which the test machine could not do. So the class accuracy
figures below are those of the map and the scene given good classes (true ones, or true ones corrupted like a
network's), not of the network.

## Try it without a camera

```bash
pip install torch numpy opencv-python-headless scipy aiohttp      # CPU is fine for this
bash scripts/fetch_vendor.sh                                       # three.js served locally (or it uses the CDN)
python rt/live.py --cam synth --cam synth:left --cam synth:right   # a three-camera rig on the synthetic street
```
Open `http://localhost:8810/`. The synthetic street has building fronts of different heights with alleys and fences,
a second row of buildings behind, parked cars, poles, trees, traffic signs and traffic lights, a lead car, oncoming
traffic, a cyclist and pedestrians; the depth and the classes are the renderer's ground truth, so this exercises
odometry, mapping, classes, the scene, tracking and streaming. In the browser, **Real / Classes / Scene** switch the
style (or `?mode=scene`), **Layers** shows or hides points, street, buildings, structures, vegetation, vehicles and
people, and the legend counts what is around the car (tap a class in the Classes legend to hide it). The interface
follows the browser's language (English or Spanish; `?lang=es` forces it).

## On a Jetson in the car

**Hardware.** A Jetson Orin Nano / NX / AGX with JetPack 6.x; one or more cameras (below); 12 V power with a
proper DC-DC converter. To look at the view: a phone or tablet joined to the Jetson's Wi-Fi hotspot (or the same
hotspot as the Jetson), or a screen on the Jetson running Chromium in kiosk mode on `http://localhost:8810/`.

```bash
bash scripts/jetson_setup.sh          # clocks, PyTorch for JetPack 6, packages, three.js, TensorRT engines
python3 rt/live.py --cam 0 --cam-height 1.35 --hfov 100          # USB dashcam / webcam
```

`scripts/jetson_setup.sh` builds the TensorRT engines on the board itself (`tools/export_live_models.py`): an engine
only runs on the GPU and TensorRT version it was built for. `rt/live.py` then finds
`weights/live/da2s_metric_<W>x<H>_fp16.plan`, `weights/live/yolo11*-seg.engine` and
`weights/live/segformer_<W>x<H>_fp16.plan` by name (`--depth auto`, `--seg auto`, `--sem auto`).

**Measure the camera height** (road to lens, in metres) and pass it as `--cam-height` (or `cam_height` in a config):
monocular depth networks are biased in scale for a camera they were not trained on, and the depth is rescaled every
frame so the road plane sits exactly that far below the camera. Without it the map keeps the network's average scale.

## Cameras and video sources

| Source | How |
|---|---|
| USB dashcam / webcam | `--cam 0` (or `/dev/video0`); MJPEG at 1280x720 by default; `--gst 1` decodes MJPEG on the Jetson's hardware |
| CSI camera (IMX219, IMX477, ...) | `--cam csi:0` (always through GStreamer / `nvarguscamerasrc`) |
| IP camera, Wi-Fi dashcam, OBS | `--cam rtsp://...` (`--gst 1` for hardware H.264 / H.265 decoding); reconnects when the stream drops |
| Phone | `--cam phone --https 1`, then open `https://<server>:8810/cam` on the phone, landscape, and press Start |
| Video file | `--cam drive.mp4`: played in real time, looped (a recorded drive replayed as if live) |
| Several cameras | `--config configs/live/rig_3cam.json`: per camera source, calibration and mount; the first one drives the odometry |
| The video files of one drive | `tools/video_rig.py` writes the config: every camera on one clock, clips as playlists (below) |
| A recorded multi-camera drive | `--replay av2:LOG_DIR`, `--replay nuscenes:ROOT:SCENE`, `--replay rig:DIR` (below) |

Every source keeps **only its newest frame** on its own thread (which also drains the driver's buffer, the usual cause
of seconds of lag with USB and RTSP cameras): when the pipeline is busy, frames are skipped, never queued. Sources of
different kinds mix freely in one config (a CSI front camera, two USB side cameras and a phone, say).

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

### Several video sources of one drive, in step

The cameras of one recording must be replayed together, or the motion compensation and the fusion mix different
instants. Sources that share a `"sync"` name in a config share a **PlaybackClock**: they open their files, wait for
each other, and pace every frame by its media time from one common start; a frame's time is its media time on that
clock, so frames of the same instant carry the same time on every camera, whatever each decoder's speed. A camera's
`source` may be a list of clips (`[{"path": ..., "t": seconds from the start of the drive}, ...]`), played as one
playlist. When all the cameras share a clock, the pipeline waits a few milliseconds for every camera's frame of the
main camera's instant (they are due together), so a replay is processed exactly in step.

```bash
# TeslaCam: an event folder (SavedClips / SentryClips) or RecentClips: front, back, repeaters, pillars, minute clips
python tools/video_rig.py teslacam /media/TESLADRIVE/TeslaCam/SavedClips/2026-12-01_18-30-12 --out teslacam.json
# any files of one drive: NAME=PATH (NAME=a.mp4,b.mp4 for clips); --layout ring3 / ring4 gives the cameras mounts
python tools/video_rig.py files front=front.mp4 left=left.mp4 right=right.mp4 --layout ring3 --out drive.json
python rt/live.py --config teslacam.json
```

The mounts and fields of view `tools/video_rig.py` writes are **starting values, not measurements** (for TeslaCam,
rough guesses for a Model 3 / Y): measure where each camera sits on your car and calibrate it for a consistent map.

### A recorded multi-camera drive

`--replay` plays a dataset's cameras as live sources through the loaders of `rv/sources.py`, all on one clock, each
with its true intrinsics and extrinsics, and every frame carries the true ego pose: the odometry's error against it
is in the status (`gt_err_m`), as on the synthetic street. `--replay-every 2` takes Argoverse 2's 20 Hz to 10 Hz,
`--replay-cams` picks a subset (the first is the main camera), `--replay-speed`, `--replay-start`, `--replay-loop`.

```bash
# the Argoverse 2 log of the Lab page's demo (README.md: how to download it; CC BY-NC-SA 4.0)
python rt/live.py --replay av2:./04994d08 --replay-every 2
python rt/live.py --replay nuscenes:/data/nuscenes:scene-0061
python rt/live.py --replay rig:/data/my_rig            # rig.json + images (rv/sources.load_rig)
```

A rig folder may carry ground-truth depth and classes next to each image (the fourth entry of a frame in
`rig.json`: `{"depth": .npy metres or 16-bit .png millimetres, "sem": .png classes}`); `--depth auto` and
`--sem auto` then use them. `tools/synth_to_rig.py` renders the synthetic street that way (and as video files with
the frame index stamped in a corner, for tests).

## How it works

**Two threads, bounded latency.** *Perception* takes the newest frame of every camera, undistorts and resizes it on
the CPU (OpenCV maps, a few ms), runs one batched depth pass for all cameras, cleans the depth and fixes its scale,
runs YOLO and the semantic network. *Geometry* runs the odometry, fuses all cameras into the map and tracks vehicles.
A one-slot queue between them lets the GPU work on frame *n+1* while the CPU finishes frame *n*; at most two frames
are in flight. A third thread rebuilds the scene from the map every 0.4-1 s (per preset).

**Depth.** Depth Anything V2 Small, the outdoor metric model (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`,
25 M parameters), exported to ONNX and built as a TensorRT FP16 engine with a dynamic batch (one image per camera).
Published Jetson numbers for this class of model are in the 25-45 ms per frame range with TensorRT on Orin NX / AGX
([Depth Anything on a Jetson Orin](https://seer.ufrgs.br/index.php/rita/article/download/150996/99006/700202),
[Depth Anything 3 Small with TensorRT on an Orin NX](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364)).
The ONNX export is checked against PyTorch (max difference 8e-6 m). Depth edges are cleaned with a second-difference
test: a step between two surfaces is removed (no streaks between a car and the wall behind it), a slanted surface
(the road ahead changes ~7 % per image row at 20 m) stays. Other backends: ONNX Runtime, PyTorch FP16 (`hf`), the
offline pipeline's Depth Pro 2 for desktop GPUs, and ground truth for the synthetic street and rig folders.

**Moving things.** YOLO11-seg (TensorRT) masks people, bicycles, cars, motorcycles, buses and trucks, with their class
(see `rv/segment.py`). Masked pixels never enter the map; they become per-frame moving points, and the online
tracker (`rv/live/tracker.py`) turns vehicle clusters into template models: YOLO's class picks car / truck / bus /
two-wheeler, the size the model within it. Parked cars stay drawn for a while after the cameras pass them. With
`seg_every` > 1 (Orin Nano), masks are reused for a frame and grown to cover the motion.

**Semantic classes** (`rv/live/semantics.py`). SegFormer fine-tuned on Cityscapes (B0, 3.7 M parameters; TensorRT,
ONNX Runtime or PyTorch) gives every pixel one of road, sidewalk, building, wall, fence, pole, traffic light, traffic
sign, vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle, and a confidence. It runs
on some cameras per frame, in turn (`--sem-cams`: with one, the main camera every other frame and the others in
between; with more, the main camera always): static classes hardly change between frames, and the map keeps a
class per voxel, so all cameras fill it in over a few frames; only fresh results are used, never stale ones on a
moving car. Cityscapes has no lane-marking class (paint is road): road pixels clearly brighter than the road around
them and white or yellow become *lane marking*. The sky's depth is dropped (a depth network gives the sky some
distance: no ghost points), the moving classes join YOLO's masks (what YOLO misses stays out of the map too), and
with fresh classes on the main camera the road plane (depth scale, levelling) is fitted on road pixels only. Any
network trained on the 19 Cityscapes classes, exported with the same input convention (RGB in [0, 1], the
normalisation inside), can replace SegFormer (`--sem onnx:PATH` / `trt:PATH`).

**Odometry** (`rv/live/odometry.py`). Keyframe RGB-D odometry: features get their 3D position once, from the
keyframe's depth; each frame tracks them on (pyramidal Lucas-Kanade, forward-backward checked) and solves its pose
against those same 3D points (PnP + RANSAC + Levenberg-Marquardt), so errors do not pile up frame by frame. A
constant-velocity prediction seeds the optical flow; at start-up or after a failure ORB descriptors bootstrap the
motion; solutions that would change the car's speed by more than ~8 m/s between two frames are rejected (repeated
texture matched one period off); a car standing still is held exactly still. Each frame the road plane under the
car is fitted (RANSAC + SVD): its distance gives the **depth scale**, its normal **levels** pitch and roll
(rotating about the car's current position, so nothing jumps). The **ground anchor** keeps the car on the map's own
road: the odometry drifts vertically (a small pitch error in each step's motion, integrated over the distance), so
each frame the road the main camera sees now is compared, cell by cell, with the road height the map already holds
(the scene's street grid), and half the median difference (at most 6 cm per frame) is taken out of the pose; on the
synthetic street this cuts the vertical drift from 0.5-0.9 m to 0.1-0.2 m over 120 m. Secondary cameras are placed
at their own capture time from the car's velocity (at 30 m/s, 50 ms of camera offset is 1.5 m).

**Map** (`rv/live/voxelmap.py`). A voxel map on the GPU in 64x64x64-voxel chunks; keys are chunk-major, so a chunk
is a contiguous range of a sorted array. Per frame: voxels a camera now sees *through* lose evidence (whatever moved
away fades out); the frame's points are averaged per voxel and blended in with a capped weight (near observations
count more); new voxels go to a small sorted table merged now and then (per-frame cost grows with the frame, not
the map); every half second, carved-out and never-confirmed voxels and everything beyond the radius are dropped.
A voxel is shown after two sightings (one for far surfaces, which are too sparsely sampled to be hit twice). Every
voxel also keeps a **class** by weighted majority vote (one class and one support number per voxel): a frame votes
for the class most of the voxel's points have (weighted by depth and class confidence); the same class adds to the
support, another class subtracts, and the class changes when the support goes below zero. The support is capped, so
a real change is followed within a few frames while single wrong frames, the usual error of a per-frame network, do
not flip a voxel: with 15 % of a frame's patches given a random class, 98-99 % of the voxels keep the right one.

**Scene** (`rv/live/scene.py`). From the classified voxels around the car, on a 2D grid of 0.2-0.4 m cells:
- *street surface*: road, lane markings, sidewalks, terrain with their height; holes up to two cells wide closed from
  their neighbours (never under a building or a fence); sent as tiles of 32 x 32 cells, only those that changed;
- *building fronts*, *walls*, *fences*: straight segments (Hough lines on the cells, merged when collinear, grown
  along the cells to close the gaps the probabilistic transform leaves), each with its height above the ground and
  the colour of its voxels; the fronts of one connected block form one building;
- *poles, traffic signs, traffic lights*: clusters of their cells; enough light (sign) votes make a traffic light
  (sign) on its pole, otherwise a pole; height, head height, the way a sign faces (the plate's long axis); a cluster
  that is a patch on a facade, too small, or not tall enough is not one;
- *trees and bushes*: clusters of vegetation; tall and compact is a tree (placed at its trunk where the cameras see
  it; touching crowns split at their tops), low is a bush or hedge.

Things keep their **identity** across rebuilds: a detection is matched to what was there before (points by distance
within a gate, segments by direction, offset and overlap), positions are smoothed, a thing is shown after it was
found twice and dropped after three misses in a row or when it leaves the radius. Vehicles and people never enter the
static map: the tracker draws them.

**Streaming** (`rt/live.py`, `Hub`). Chunks go to each browser as 10 bytes per point (uint16 millimetres inside the
chunk + RGB + class), new ones first, measured from a point 15 m ahead of the car; chunks the browser already has
are refreshed at most every ~0.4 s (less often when far or behind), coarser (2x, 4x voxels, the class by weighted
majority) when far, within a byte budget per viewer; payloads are built once per chunk version and shared between
viewers. Street tiles go the same way (nearest to the road ahead first, only changed ones); the scene's things come as
one small JSON message per rebuild. The car pose, vehicles, moving points and timing come with every frame.

**Client** (`rt/live_client.html`). three.js; the map as point sprites sized by their voxel and distance, eye-dome
lighting (outlines at depth steps), fog, the car (`assets/car.glb`), vehicle models, the predicted path. Three
styles: **Real** (the map's own colours over a ground disc in the road's colour), **Classes** (every point in its
class colour, shaded by its real brightness, over the street tiles; the legend counts points per class and hides a
class on tap), **Scene** (a clean model: asphalt, lane markings, sidewalks, building blocks extruded from their
fronts in their own colours, walls, fences, poles, signs with their plate, traffic lights, trees, bushes; the
vehicles and people as in the other styles). The car pose is interpolated ~1.5 frames behind the newest one, so the
view moves smoothly at the screen's frame rate whatever the reconstruction rate; the render resolution drops when the
frame rate falls below 40 fps and comes back when there is room. Touch: drag to orbit, pinch to zoom, double-tap to
reset.

**Recording.** `--record DIR` saves the drive as a scene bundle (same format as `run.py --bundle`):
`tools/track_objects.py`, `tools/export_web3d.py` and `viewer/viewer3d.html` work on it, and `tools/train_gs.py` can
train a splat map from it later. `static.npz` also holds each voxel's class (`sem`), and `scene.json` the last scene.

## Presets

`--preset auto` picks by hardware; every value can be overridden on the command line.

| Preset | Depth input | Voxel | Map radius | YOLO | Classes (SegFormer-B0) | Scene | Notes |
|---|---|---|---|---|---|---|---|
| `orin-nano` | 392x224 | 0.15 m | 60 m | yolo11n-seg, every 2nd frame | 512x256, 1 camera per frame | 0.4 m cells, 45 m, every 0.7 s | every 2nd depth pixel, carve every 2nd frame |
| `orin-nx` | 518x294 | 0.12 m | 70 m | yolo11n-seg | 640x320, 2 per frame | 0.3 m, 55 m, 0.5 s | every 2nd depth pixel |
| `orin-agx` | 518x294 | 0.10 m | 80 m | yolo11s-seg | 768x384, 3 per frame | 0.25 m, 60 m, 0.5 s | every depth pixel |
| `desktop` | 728x406 | 0.08 m | 90 m | yolo11m-seg | 1024x512, 8 per frame | 0.2 m, 70 m, 0.4 s | NVIDIA desktop / laptop GPU |
| `cpu` | 266x154 | 0.20 m | 50 m | none | none (ground truth on the synthetic street) | 0.4 m, 40 m, 1 s | testing only |

Keep the reconstruction at **10 Hz or more** (the status panel shows it). The odometry is tested down to 4-5 Hz at
city speed (8 m/s); at highway speed the same displacement per frame comes at 3x the frame rate. For reference, the
untrained SegFormer-B0 takes ~235 ms per image at 512x256 on the 2-core test CPU; it was not timed on a Jetson.

## Tests

| Test | What it checks | Result on this release (2-core CPU, no GPU) |
|---|---|---|
| `python tests/live_synth.py` | server + WebSocket client on the synthetic street, 20 s | 10 Hz, 55-70 ms capture-to-send; odometry 1.8-2.5 m off after ~158 m; map points within 25 m of the car 0.03-0.05 m (median) from the true surfaces; lead car, oncoming car + truck, parked cars, cyclist tracked |
| `python tests/live_synth.py --cams front,left,right` | three cameras (a rig on one clock, phased), motion compensation | 6.8-7.9 Hz (the CPU also renders the three cameras); odometry 0.2-6.2 m off after 118-158 m; map shape within 25 m 0.03-0.10 m; at ~5.5 Hz (a busier CPU) the odometry can lose the street's repeated windows (also the case for the previous release: 1 of 3 runs here) |
| `python tests/live_synth.py --bias 1.12 --noise 0.02` | depth 12 % too far + 2 % noise, camera height known | the scale settles at 0.893 (ideal 0.893); map within 25 m 0.06-0.10 m median |
| `python tests/live_scene_unit.py [--noise 0.15]` | the semantic map and the scene builder alone, true poses, 16 s | voxel classes 100 % (98.7-98.8 % with noisy classes); street cells 100 % right, lane markings 100 % on the lines; poles 14/14, traffic signs 7/7, traffic lights 4/4, trees 13/13 (0.13 m off), building fronts 8/8 (height 0.2 m off), all reported ones real but one tree; identities 98.9-99.6 % kept |
| `python tests/live_semantic.py [--noise 0.15]` | the semantic layer end to end: server, three cameras, odometry, WebSocket | map point classes 96.7-97.8 % right (97.7-98.3 % with noisy classes); street tiles 99-100 %; poles 35/35-70/70, signs 17/17-34/34, traffic lights 8/8-16/16, trees 35/35-70/70, building fronts 10/10-22/22 found (the count depends on the frame rate the CPU reaches), 0-2 false; identities 100 % kept; scene rebuild ~100-275 ms (CPU, shared with the renderer) |
| `python tests/live_replay.py` | video files in step; a recorded drive replayed; the networks on synchronised videos | three cameras' frames of one instant 0.00 ms apart, each camera paced to the recording, a split camera across its clips; a rig replay at 10.0 frames/s with the cameras 0.0 ms apart, odometry 1.0-1.7 m off after ~107 m against the rig's poses, classes 95-98 % right, the scene's things found; untrained Depth Anything + SegFormer on three synchronised videos (plumbing) |
| `python tests/live_semantics_unit.py` | lane markings, class mapping, per-camera schedule, noise model | lane markings on the synthetic road: precision and recall 100 % (clean paint; real roads are harder) |
| `python tests/live_ingest.py [--https 1]` | phone path: JPEG frames over `/ws/ingest`, decode, depth pass, HTTPS | passes (untrained network: plumbing only) |
| `python tests/live_browser.py [--mode scene] [--lang es]` | the client in headless Chrome against the server | draws the map, car, vehicles; in Classes / Scene style also the street tiles and the scene's things; screenshot saved |
| `python tools/export_live_models.py depth --random` / `sem --random` | ONNX export of the depth / semantic network | depth matches PyTorch to 8e-6 m; SegFormer logits to 1.3e-7, classes identical on 100 % of the pixels (batch 2) |

`tests/live_synth.py` measures the map's shape after a small rigid fit of the points near the car to the street
(heading within 2 degrees, offset within 0.6 m): a heading error of the last pose (the odometry check covers it) moves
points 25 m away by 0.4 m per degree and would count twice; the figure at the last pose is printed too. The
odometry's own numbers on the synthetic street (ground-truth depth, 10 Hz): 0.23 degrees and 0.33 m of error per
3 s / 24 m window, ~1.3 % along-track over 90-120 m. With a real depth network the depth error dominates: expect
the map to be locally consistent (what the view needs), not globally (there is no loop closure).

## Protocol (for other clients)

WebSocket `/ws/view`. Text messages are JSON: `hello` (voxel, chunk size, radius, cameras, `classes` (names) and
`palette` (RGB per class), `sem`, `scene`), then one `frame` per processed frame (`T`: the car pose as a row-major
3x4 matrix, `speed`, `yaw_rate`, `tracks`, `road` colour, `ms` stage timings, `latency_ms`, camera status,
`sem_cams`: the cameras with fresh classes, `sync_ms`: how far apart the cameras' times are), and one `scene` per
rebuild (`items`: `{id, kind, ...}` - points `x, y, z` (ground), `h`, and per kind `head`, `yaw`, `r` (tree crown),
`L, W, yaw` (bush), `color`; segments `x0, y0, x1, y1, z, h, color` and for buildings `bid`, the building; `counts`:
things per kind, `road_m2`, `sidewalk_m2`, `terrain_m2`, `marking_m`). Binary messages, little-endian:

| Type byte | Layout |
|---|---|
| 1 chunk | `u8 type, u8 lod, u16 flags, i32 cx, cy, cz, u32 n, f32 point size` + n x 3 `u16` mm from the chunk origin (`c * chunk size`) + n x 3 `u8` RGB + with flag 1, n `u8` classes (`hello.classes`) |
| 2 remove | `u8 type, u8 0, u16 0, i32 cx, cy, cz` |
| 3 moving points | `u8 type, u8 0, u16 0, u32 n, f32 ox, oy, oz` + n x 3 `i16` cm from the origin + n x 3 `u8` RGB |
| 4 camera preview | `u8 type, u8 0, u16 0` + JPEG |
| 5 street tile | `u8 type, u8 0, u16 T, i32 tx, ty, f32 cell` + T x T `u8` classes (0 = none) + T x T `i16` heights (cm), row-major from the tile's corner (`tx * T * cell`, `ty * T * cell`) |
| 6 remove tile | `u8 type, u8 0, u16 0, i32 tx, ty` |

The client may send `{"type": "preview", "on": true}`, `{"type": "reset"}` (clear the map) and `{"type": "resend"}`.
Phones push frames to `/ws/ingest/<name>`: an 8-byte float64 timestamp followed by the JPEG. `/api/state` returns the
latest status as JSON.

## Limitations

- **Not run on Jetson hardware for this release** (see Status). The TensorRT, GStreamer and CSI paths are written to
  the documented JetPack 6 APIs; the presets' numbers are starting points.
- **The semantic network was not run with its trained weights here** (the test machine could not download them):
  its code path is tested with an untrained network, the map and the scene with true or corrupted classes.
  Cityscapes was recorded in European cities (mostly German) by day in good weather: expect more errors at night,
  in rain, and on road types it did not see.
  The lane-marking rule is simple (bright paint on the road) and was only checked on the synthetic street's clean
  paint; worn paint, glare or wet asphalt will confuse it.
- **Map quality follows the depth network.** Monocular depth is noisy beyond ~30 m and at night, in rain and on
  reflective or textureless surfaces; the map uses up to 25-45 m (per preset).
- **Odometry drifts** (no loop closure, no IMU or GPS): the map is locally consistent around the car, and old parts
  are dropped beyond the radius. The camera-height scale and the ground anchor assume the road under the car is
  locally flat (the map is levelled to the local road).
- **Repeated texture at low frame rates** can still fool the odometry (the synthetic street's windows repeat every
  3 m: below ~5 Hz at 8 m/s it can fail there).
- **The scene is what the map holds**: building fronts are the visible side, extruded a fixed 7 m in the Scene style;
  a sign's or traffic light's state (which light is on, what the sign says) is not read; overhead signs and lights
  count as such only where their pole is in view. Parked cars are kept only while the tracker has seen them recently.
- **Mounts for video files** written by `tools/video_rig.py` (TeslaCam included) are guesses to edit, not measurements.
- Licences: Depth Anything V2 *Small* is Apache-2.0 (the Base / Large models are CC BY-NC 4.0); the metric
  checkpoint's model card does not state a licence, so check it before any commercial use. YOLO11 / Ultralytics is
  AGPL-3.0. The SegFormer Cityscapes checkpoints are listed under a custom licence ("other") on the Hugging Face hub:
  check it before any commercial use (any network on the 19 Cityscapes classes can replace them). Argoverse 2 is
  CC BY-NC-SA 4.0. three.js is MIT.
