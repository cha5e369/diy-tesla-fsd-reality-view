# Reproducing DIY Tesla FSD Reality View

A fan-made DIY project: I saw the Reality View in Tesla FSD v15 and wanted to try building something similar myself.
**Not affiliated with or endorsed by Tesla.**

Full write-up, method and live 3D demo: **FaceNinja Lab → https://faceninja.net/lab/diy-tesla-fsd-reality-view/**

Real Argoverse 2 drives are rebuilt in 3D from the car's own cameras and shown from a chase camera.
This guide lists every input with its source and every command. The camera data is not redistributed: download it
yourself from the links below.

| | What you get | Needs | Time |
|---|---|---|---|
| **A. Just look** | the browser 3D viewer with 2 Argoverse 2 scenes | any browser with WebGL2 | minutes |
| **B. Live GPU view, with the released weights** | the real-time view with the diffusion fixer, rebuilt from the raw drives | one NVIDIA GPU (tested: RTX PRO 6000) | a few hours (not timed end to end) |
| **C. Everything, including the fine-tune** | B plus fine-tuning Difix and the neural fixer yourself | same GPU, 300 GB disk | ~3 h more |

## Files in this release

| File | Contents |
|---|---|
| `diy-tesla-fsd-reality-view-code.zip` | this repo (pipeline, live server, browser viewer, tools) + `assets/` (car and traffic 3D models) |
| `diy-tesla-fsd-reality-view-weights.zip` | the released weights (`weights/`) and vehicle labels (`labels/`) with their licences |
| `diy-tesla-fsd-reality-view-site.zip` | the finished static website (way A) |
| `SHA256SUMS.txt` | checksums: `sha256sum -c SHA256SUMS.txt` |

## 1. Just look (way A)

```bash
unzip diy-tesla-fsd-reality-view-site.zip && cd site && python3 -m http.server 8000
# open http://localhost:8000/index.html
```

## 2. Source data (download it yourself)

| Scene | Dataset | Drive | Where |
|---|---|---|---|
| Pittsburgh, Strip District | Argoverse 2 Sensor, `val` | `04994d08-156c-3018-9717-ba0e29be8153` | https://www.argoverse.org/av2.html |
| Miami | Argoverse 2 Sensor, `val` | `182ba3f7-b89a-36cc-ae40-32a341b0d3e9` | https://www.argoverse.org/av2.html |

Argoverse 2 is CC BY-NC-SA 4.0 (non-commercial). It comes as photos (7 ring cameras, 20 fps, ~16 s per drive) on a
public S3 bucket, e.g. `s3://argoverse/datasets/av2/sensor/val/04994d08-156c-3018-9717-ba0e29be8153/`
(guide: https://argoverse.github.io/user-guide/getting_started.html). Only the cameras, calibration and poses are needed.

**Fine-tuning recipe drives (way C).** This is the recipe for fine-tuning on your own: it uses Argoverse 2 `val` logs, with one Washington DC drive held out for
testing:

| Argoverse 2 log | City | Role in the recipe |
|---|---|---|
| `04994d08-156c-3018-9717-ba0e29be8153` | Pittsburgh | training |
| `182ba3f7-b89a-36cc-ae40-32a341b0d3e9` | Miami | training |
| `0b86f508-5df9-4a46-bc59-5b9536dbde9f` | Miami | training |
| `0bae3b5e-417d-3b03-abaa-806b433233b8` | Detroit | training |
| `0c3bad78-9f1e-395d-a376-2eb7499229fd` | Washington DC | training |
| `02a00399-3857-444e-8db3-a8f58489c394` | Miami | training |
| `05fa5048-f355-3274-b565-c0ddc547b315` | Pittsburgh | training |
| `19350c96-623d-4d77-af96-f8c23f00c358` | Miami | training |
| `0b5142c1-420b-3fea-9e98-b87327ae22c6` | Washington DC | **held out** (test) |

```bash
export RV_HOME=/workspace/rvhome
bash scripts/get_data.sh $RV_HOME/data display   # the 2 site logs; "all" adds the 7 other recipe logs (~12 GB)
```

## 3. Models

Downloaded automatically on first use (Hugging Face cache in `HF_HOME`), under their own licences (see `LICENSES.md`):

| Model | Used for | Source |
|---|---|---|
| Apple Depth Pro 2 L (+ focal head) | metric depth per camera | `apple/DepthPro2-L`, `apple/DepthPro2-focal`; code https://github.com/apple-aiml-research/ml-depth-pro-2 |
| NVIDIA Difix3D+ `difix_ref` | 1-step diffusion fixer (base of the fine-tune) | https://huggingface.co/nvidia/difix_ref; code https://github.com/nv-tlabs/Difix3D |
| SegFormer B3 (ADE20k) | sky / vehicle masks | https://huggingface.co/nvidia/segformer-b3-finetuned-ade-512-512 |
| YOLO11x-seg | moving-object masks during fusion | `yolo11x-seg.pt`, fetched by `ultralytics` (AGPL-3.0) |
| LPIPS (VGG16) | training loss | `lpips` pip package |

Released in `diy-tesla-fsd-reality-view-weights.zip` (research / evaluation only, non-commercial):

| File | What |
|---|---|
| `weights/difix_ft.pt` (1.7 GB) | `nvidia/difix_ref` fine-tuned for street-view novel-view refinement (UNet + VAE decoder skip convs) |
| `weights/nf.pt` (12 MB) | neural fixer, 2M-parameter UNet distilled from `difix_ft.pt`, 2 ms per frame |
| `weights/car_mesh.npz` | the ego car for the live server, extracted from the viewer (`tools/mesh_extract/`) |
| `weights/traffic_mesh.npz` | 7 vehicle templates for the live server (tevy.dev, CC0) |
| `labels/labels_*.json` | vision-model labels for the Pittsburgh vehicle candidates (optional) |

The browser loads three.js r180 and Spark 2.4.0 from cdn.jsdelivr.net.

## 4. Machine and setup

Everything was run on a RunPod GPU pod: NVIDIA RTX PRO 6000 Blackwell (96 GB), about $2.69/h, image
`runpod/pytorch:1.5.1-cu1281-torch280-ubuntu2404`, 300 GB disk for way C, 80 GB for way B. Other GPUs were not
tested. `TORCH_CUDA_ARCH_LIST=12.0` is for Blackwell: use your card's value (8.9 Ada, 8.6 Ampere).
The scripts use fixed paths under `/workspace`; keep that layout or edit them.

```bash
mkdir -p /workspace/realityview && unzip diy-tesla-fsd-reality-view-code.zip -d /tmp/rv && cp -r /tmp/rv/*/. /workspace/realityview/ && cd /workspace/realityview
bash scripts/pod_setup.sh          # ~2.5 min: system-python env (Depth Pro 2, nvdiffrast, gsplat) + /workspace/difix-venv
unzip diy-tesla-fsd-reality-view-weights.zip -d /workspace/release
mkdir -p /workspace/difix_ft && cp /workspace/release/weights/difix_ft.pt /workspace/difix_ft/
cp /workspace/release/weights/{nf.pt,car_mesh.npz,traffic_mesh.npz} /workspace/    # the live server's default paths
export RV_HOME=/workspace/rvhome HF_HOME=/workspace/hf TORCH_CUDA_ARCH_LIST=12.0
PY=/workspace/difix-venv/bin/python
```

## 5. Live GPU view with the released weights (way B)

**1. Scene bundles.** Each camera's depth (Depth Pro 2-L, up to 35 m) is fused into one map, with moving objects kept
per frame and the front photos saved.
```bash
bash scripts/stage2_display.sh            # -> /workspace/bundles2/{av2-04994d08,av2-182ba3f7}
mv /workspace/bundles2 /workspace/bundles
```

**2. Trained splat maps.** Training runs against every photo, plus 2 rounds of Difix-cleaned novel views
(~40 min with both drives running at once on the PRO 6000).
```bash
for p in 04994d08 182ba3f7; do L=$(ls -d $RV_HOME/data/av2/$p*)
  $PY tools/train_gs.py --kind av2 --src $L --bundle /workspace/bundles/av2-$p --out /workspace/gs/av2-$p \
      --steps 30000 --rounds 2 --difix-weights /workspace/difix_ft/difix_ft.pt > /workspace/gs_$p.log 2>&1 &
done; wait          # held-out photos: Pittsburgh 17.5 -> 22.5 dB, Miami 17.7 -> 23.3 dB
mkdir -p /workspace/bundles_live && cd /workspace/bundles_live
ln -sfn /workspace/gs/av2-04994d08 av2-04994d08; ln -sfn /workspace/gs/av2-182ba3f7 av2-182ba3f7; cd /workspace/realityview
```

**3. Vehicles as 3D models.**
```bash
for s in av2-04994d08 av2-182ba3f7; do $PY tools/track_objects.py /workspace/bundles_live/$s; done
$PY tools/verify_tracks.py /workspace/bundles_live/av2-04994d08 --kind av2 --src $(ls -d $RV_HOME/data/av2/04994d08*) \
    --labels /workspace/release/labels/labels_a.json /workspace/release/labels/labels_b.json /workspace/release/labels/labels_z_check.json
$PY tools/verify_tracks.py /workspace/bundles_live/av2-182ba3f7 --kind av2 --src $(ls -d $RV_HOME/data/av2/182ba3f7*)
for s in av2-04994d08 av2-182ba3f7; do python tools/clean_rest.py $(readlink -f /workspace/bundles_live/$s); done
```

**4. Start the live server** and open it through an SSH tunnel:
```bash
bash scripts/pod_live.sh --difix-weights /workspace/difix_ft/difix_ft.pt --bundles /workspace/bundles_live
ssh -N -L 8800:127.0.0.1:8800 -p <pod ssh port> root@<pod ip>    # on your computer, then open http://127.0.0.1:8800/
```
Defaults: a 30 fps stream (`--max-fps 30`), one Difix keyframe at most every 0.25 s (`--key-dt 0.25`), Difix at 768x432.
Measured on the PRO 6000: a steady 30 fps with the fixer on, with about 10 ms of headroom.

## 6. Fine-tune it yourself (way C)

```bash
bash scripts/get_data.sh $RV_HOME/data all
# training pairs: maps without 2 held-out cameras per drive, rendered from those cameras (render, real photo, front photo)
bash scripts/stage2_data.sh                       # -> /workspace/pairs/<drive>
$PY tools/train_difix.py --pairs /workspace/pairs --test-scenes av2-0b5142c1 --out /workspace/difix_ft \
    --steps 3000 --batch 4 --lr 1e-5 --eval-every 500        # 1.2 s/step on the PRO 6000 (~1 h)
$PY tools/make_nf_data.py --bundles /workspace/bundles_live --out /workspace/nfdata --seqs 500 \
    --difix-weights /workspace/difix_ft/difix_ft.pt         # ~15 min
$PY tools/train_nf.py --data /workspace/nfdata --out /workspace/nf.pt --steps 6000
```

## 7. The static website and the share video

```bash
mkdir -p out/all out/lite && cp -r assets out/all/ && cp viewer/viewer3d.html viewer/viewer.html out/all/
for p in av2-04994d08:av2-04994d08-gs av2-182ba3f7:av2-182ba3f7-gs; do s=${p%%:*}; n=${p##*:}
  python tools/export_web3d.py /workspace/bundles_live/$s out/all/web3d/$n
  python tools/export_web3d.py /workspace/bundles_live/$s /workspace/lite/$n --max-static 1000000 --no-front --obj-max 20000
  cp /workspace/lite/$n/static.spz out/lite/$n.static_lite.spz
done
$PY tools/render_share.py --bundle /workspace/bundles_live/av2-04994d08 --src $(ls -d $RV_HOME/data/av2/04994d08*) \
    --out out/all/reality_av2-04994d08_share3.mp4            # 1920x1080, Difix on every frame
python tools/build_site.py [--thumbs DIR_WITH_diy-tesla-fsd-reality-view.jpg]     # -> out/site
python3 scripts/serve.py --port 8799                          # serves out/all
```

## 8. Rebuilding the car meshes (optional)

```bash
python3 scripts/serve.py --port 8799 &
GPU=1 node tools/mesh_extract/cdp.mjs "http://127.0.0.1:8799/viewer3d.html?d=web3d/av2-04994d08-gs&t=8&play=0" \
    "$(cat tools/mesh_extract/car_steps.json)" --w 640 --h 360 > car_extract.out
python tools/mesh_extract/to_npz.py car car_extract.out /workspace/car_mesh.npz
```

## Notes

- Map training and the fine-tunes are not deterministic: numbers land close to the ones above, not on them.
- Other drives: everything except the vehicle labels works on other Argoverse 2 logs (`run.py av2 --log`). The code
  also has readers for other calibrated rigs (`run.py rig`, `run.py nuscenes`) and a plain dashcam video
  (`run.py video`, visual odometry, rougher).
- The Difix look needs the GPU server; the website shows the trained maps without it.
- YOLO masks now hold class codes (`rv/segment.py`), and the bundle's `objects/*.npz` carry a `cls` array per point.
  Depth caches with older 0/1 masks get their masks rebuilt on the next `run.py --segment 1` run; bundles without
  `cls` still work with the size-only types. The released `weights/traffic_mesh.npz` has no bicycle or motorcycle:
  the live server warns and skips those tracks until you re-extract it (section 8) from a scene that has them.
- Tracker test without a GPU or the dataset: `python tests/track_synth.py` (needs numpy and scipy).
- Licences: see `LICENSES.md` and `NOTICE`.
