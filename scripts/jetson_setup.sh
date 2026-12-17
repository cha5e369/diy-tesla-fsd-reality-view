#!/usr/bin/env bash
# Set up a Jetson Orin (JetPack 6.x: Ubuntu 22.04, Python 3.10, CUDA 12.6, TensorRT 10) for the live mode.
# Run ON the Jetson from the repository root, with internet. Steps can be re-run.
#
#   bash scripts/jetson_setup.sh            # everything
#   SKIP_MODELS=1 bash scripts/jetson_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== power: maximum clocks (undo with: sudo nvpmodel -m <default mode>)"
sudo nvpmodel -m 0 || echo "   nvpmodel failed (fine on some carrier boards)"
sudo jetson_clocks || true

echo "== system packages (JetPack's OpenCV has GStreamer: keep it, do not pip-install opencv-python)"
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-opencv libopenblas-dev openssl curl

echo "== PyTorch + torchvision for JetPack 6 (NVIDIA's Jetson AI Lab index; 'numpy<2' as NVIDIA recommends)"
python3 -m pip install --upgrade pip
python3 -m pip install "numpy<2"
python3 -m pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
python3 - <<'EOF'
import torch
assert torch.cuda.is_available(), "this torch has no CUDA: check the index URL for your JetPack (jp6/cu126)"
print("   torch", torch.__version__, "CUDA ok on", torch.cuda.get_device_name(0))
EOF

echo "== Python packages for the live server"
python3 -m pip install aiohttp scipy "transformers>=4.45" onnx ultralytics

echo "== three.js for the browser client (served locally: no internet needed in the car)"
bash scripts/fetch_vendor.sh

if [ -z "${SKIP_MODELS:-}" ]; then
  echo "== TensorRT engines, built on THIS Jetson (an engine only runs on the GPU / TensorRT it was built with)"
  PRESET=$(python3 -c "import sys; sys.path.insert(0,'rt'); import live; print(live.detect_preset())")
  B0=nvidia/segformer-b0-finetuned-cityscapes-512-1024
  B0HI=nvidia/segformer-b0-finetuned-cityscapes-1024-1024
  case "$PRESET" in
    orin-nano) SIZE=392x224; YOLO=yolo11n-seg.pt; SEM=$B0; SEMSIZE=512x256; SEMB=1 ;;
    orin-agx)  SIZE=518x294; YOLO=yolo11s-seg.pt; SEM=$B0HI; SEMSIZE=768x384; SEMB=3 ;;
    *)         SIZE=518x294; YOLO=yolo11n-seg.pt; SEM=$B0; SEMSIZE=640x320; SEMB=2 ;;
  esac
  echo "   preset $PRESET: depth $SIZE, $YOLO, semantic classes $SEMSIZE (several minutes each)"
  python3 tools/export_live_models.py depth --size "$SIZE" --max-batch 4 --out weights/live
  python3 tools/export_live_models.py yolo --model "$YOLO" --size "$SIZE" --out weights/live
  python3 tools/export_live_models.py sem --model "$SEM" --size "$SEMSIZE" --max-batch "$SEMB" --out weights/live
fi

echo
echo "done. Try:  python3 rt/live.py --cam synth          (no camera)"
echo "            python3 rt/live.py --cam 0 --cam-height 1.35 --hfov 100"
echo "then open http://<jetson-ip>:8810/ on a phone or laptop on the same network."
