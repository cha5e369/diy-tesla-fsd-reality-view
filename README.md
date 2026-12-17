# DIY Tesla FSD Reality View

**[Lab page (write-up, method, live 3D demo)](https://faceninja.net/lab/diy-tesla-fsd-reality-view/) · [Weights on Hugging Face](https://huggingface.co/faceninjahq/diy-tesla-fsd-reality-view) · [Video on YouTube](https://youtu.be/xrI0tEDHsHM)**

> A fan-made DIY project: I saw the Reality View in Tesla FSD v15 and wanted to try building something similar myself.
> **Not affiliated with or endorsed by Tesla.**

**Full write-up, method, fine-tuning details and live 3D demo: FaceNinja Lab → https://faceninja.net/lab/diy-tesla-fsd-reality-view/**

**Powered by Stability AI.** The fixer weights build on NVIDIA difix_ref, which is based on Stability AI's SD-Turbo (Stability AI Community License).

![Pittsburgh drive rebuilt in 3D](media/diy-tesla-fsd-reality-view-hero-poster.jpg)

Real drives from the Argoverse 2 dataset are rebuilt in 3D from the car's own cameras and replayed from a chase camera:
metric depth on every camera, fused and trained into a Gaussian-splat map, other vehicles tracked and drawn as models,
and an optional 1-step diffusion fixer that cleans up the rendered view on a GPU server.

## Try it

- **Right now, in your browser:** the [live 3D demo on the Lab page](https://faceninja.net/lab/diy-tesla-fsd-reality-view/) (the Pittsburgh drive, nothing to install).
- **Run the viewer on your own machine (no GPU, no dataset):** build a synthetic street with the same exporter and open it in the same viewer:
  ```bash
  git clone https://github.com/faceninjahq/diy-tesla-fsd-reality-view
  cd diy-tesla-fsd-reality-view
  python3 -m venv .venv && . .venv/bin/activate
  pip install numpy opencv-python-headless pillow
  python tests/web3d_synth.py out/synth_bundle
  python tools/export_web3d.py out/synth_bundle out/web/synth
  cp viewer/viewer3d.html out/web/ && cp -R assets out/web/
  python -m http.server 8801 --directory out/web
  ```
  Then open http://localhost:8801/viewer3d.html?d=synth in a WebGL2 browser (three.js and Spark load from cdn.jsdelivr.net).
  To rebuild a real drive instead, see [REPRODUCE.md](REPRODUCE.md) (needs a GPU).
- **Test it on the same drive:** the Lab page’s live 3D demo is Argoverse 2 Sensor log `04994d08-156c-3018-9717-ba0e29be8153` (Pittsburgh, `val` split). Download it from the official Argoverse 2 bucket with `s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/val/04994d08-156c-3018-9717-ba0e29be8153/*" ./04994d08/` ([official download guide](https://argoverse.github.io/user-guide/getting_started.html)). The data is licensed CC BY-NC-SA 4.0: attribution, non-commercial use only, share-alike ([terms of use](https://argoverse.github.io/user-guide/terms_and_conditions.html)).
- **Live GPU view with the released weights:** see [REPRODUCE.md](REPRODUCE.md) (weights on Hugging Face: https://huggingface.co/faceninjahq/diy-tesla-fsd-reality-view).
- **Fine-tune it yourself:** the full method is on the [Lab page](https://faceninja.net/lab/diy-tesla-fsd-reality-view/); the commands are in [REPRODUCE.md](REPRODUCE.md).

## Live mode: real time on a Jetson

`rt/live.py` builds the 3D street **while driving**, from a USB / CSI / IP dashcam, a phone or a calibrated rig, on
a Jetson Orin (TensorRT depth and segmentation, GPU voxel map), and streams it to any browser on the same network.
Every camera's pixels are also classified (road, lane markings, sidewalks, buildings, walls, fences, poles, traffic
signs and lights, vegetation, vehicles, people); the classes go into the map, and the map becomes a structured scene
that is rebuilt continuously: the street surface, building fronts with their height, poles, signs, traffic lights,
trees, with stable identities. It also takes the video files of one drive (TeslaCam clips, any set of files) played
in step, or a recorded multi-camera drive (Argoverse 2, nuScenes) with its true calibration and poses.
Try it without a camera: `python rt/live.py --cam synth --cam synth:left --cam synth:right`, then open
http://localhost:8810/?mode=scene. Details, setup, presets, protocol and test results: [LIVE.md](LIVE.md).

## Limitations

This is a weekend-scale DIY recreation, not a driving system. Honest limits:

- **No diffusion model trained across vehicle shapes and types.** Unlike Tesla's system, there is no large diffusion
  training that covers many vehicle forms. Other vehicles are drawn as 9 fixed CC0 templates (sedan, hatchback, SUV,
  pickup, van, box truck, bus, bicycle, motorcycle), so cars of unusual or varied shapes are not rendered or handled
  well. In bundles built with `--segment 1`, YOLO's class (car / truck / bus / bicycle / motorcycle) picks the kind of
  vehicle and the size only picks the template within it; older bundles use the size alone and keep bikes as points.
  People, cyclists' riders included, stay as raw points. The 1-step diffusion fixer only cleans up rendered frames.
- **No response to traffic information.** It does not read or react to traffic signals, signs, lane rules or other road
  users' behaviour. It only rebuilds and replays what the cameras recorded.
- **The full-quality pipeline is offline.** It needs a calibrated multi-camera recording (Argoverse 2 logs are ~16 s
  each). The live mode ([LIVE.md](LIVE.md)) runs in real time from car cameras, with a lighter depth network, no
  trained splat map and no diffusion fixer. A plain dashcam video works only roughly offline (visual odometry).
- **Overhead objects are removed.** Everything more than 3 m up within 3 m of the drive is dropped to avoid ghosts, so
  traffic lights and signs hanging over the road are missing from the map.
- **Parked vs moving is guessed.** Points alone cannot tell parked from moving cars; heuristics and a photo check
  decide, and they make mistakes (in the Pittsburgh photo check, the size-based type "pickup" was almost always wrong;
  with YOLO classes a COCO "car" is no longer made a pickup, but this was not re-measured on the real drive).
- **Image quality is limited.** On held-out photos the trained maps reach about 22.5-23.3 dB PSNR; the diffusion
  fine-tune raises a held-out drive from 11.40 to 14.48 dB PSNR. The browser shows the maps without the diffusion
  look (Difix is a 1.7 GB, 865M-parameter UNet and stays on the GPU server).
- **The fast neural fixer drifts** into stripes or dark blobs over long rollouts when fed its own output, so it runs per
  frame with a temporal blend; it is steadier but softer than Difix.
- **Tested on one GPU type** (RTX PRO 6000); end-to-end time was not measured. Map training and fine-tunes are not
  deterministic.
- **Vehicle labels exist only for the Pittsburgh drive.**

## Licences

- Code: **Apache-2.0** ([LICENSE](LICENSE)).
- Scenes, videos and images: Argoverse 2, © 2018-2022 Argo AI, LLC, **CC BY-NC-SA 4.0** (non-commercial).
- Weights: NVIDIA License (research or evaluation only) + Stability AI Community License. Powered by Stability AI.
- Ego-car 3D model: "2024 Model 3" attributed to RBLXSupercars (third-party file, copied from a third-party GitHub repository; provenance and licence unverified, see [NOTICE](NOTICE)).
- Details for every file: [LICENSES.md](LICENSES.md), [NOTICE](NOTICE).

Need characters for your own game or video? FaceNinja also offers 14 free MetaHuman sample heads with 4K skin textures and 52 ARKit blendshapes, free for personal and commercial use in games and videos (account required).

"Tesla" and "FSD" are trademarks of Tesla, Inc., used only to describe what inspired this project.
Not affiliated with or endorsed by Tesla.
