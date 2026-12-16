"""Real-time mode: live cameras -> depth -> odometry -> chunked voxel map -> streamed to a WebGL client.

  camera.py     sources (USB / dashcam, RTSP, Jetson CSI / GStreamer, files in real time, phone over WebSocket) and
                camera models (calibration, undistortion)
  synthetic.py  a synthetic street with ground-truth depth, labels and poses (tests and demos without a camera)
  depth.py      depth backends (Depth Anything V2 in PyTorch, ONNX Runtime or TensorRT; Depth Pro 2; ground truth)
  odometry.py   KLT + PnP RGB-D odometry, road plane, depth-scale correction from the camera height
  voxelmap.py   GPU voxel map in chunks: weighted fusion, free-space carving, pruning, chunk payloads with LOD
  tracker.py    online vehicle tracker (YOLO class + size -> template model)

The server that ties them together is rt/live.py; the browser client is rt/live_client.html.
Everything here runs on Python 3.10 (JetPack 6) and needs no CUDA extension: PyTorch, OpenCV and numpy only.
"""
