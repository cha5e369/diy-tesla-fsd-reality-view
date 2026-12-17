"""Real-time mode: live cameras -> depth + classes -> odometry -> chunked semantic voxel map -> structured scene ->
streamed to a WebGL client.

  camera.py     sources (USB / dashcam, RTSP, Jetson CSI / GStreamer, video files and playlists, phone over
                WebSocket, recorded multi-camera drives) with a shared playback clock per recording, and camera
                models (calibration, undistortion)
  synthetic.py  a synthetic street with ground-truth depth, labels, classes and poses (tests and demos without a
                camera), and its truth for the tests (things, classes, surfaces)
  depth.py      depth backends (Depth Anything V2 in PyTorch, ONNX Runtime or TensorRT; Depth Pro 2; ground truth)
  semantics.py  semantic classes (SegFormer / any Cityscapes network in PyTorch, ONNX Runtime or TensorRT; ground
                truth), lane markings, the per-camera schedule
  odometry.py   KLT + PnP RGB-D odometry, road plane, depth-scale correction from the camera height, levelling,
                ground anchor against the map's road
  voxelmap.py   GPU voxel map in chunks: weighted fusion, class vote, free-space carving, pruning, chunk payloads
                with LOD
  scene.py      the structured scene: street surface tiles, building fronts, walls, fences, poles, signs, traffic
                lights, trees, bushes, with stable identities
  tracker.py    online vehicle tracker (YOLO class + size -> template model)

The server that ties them together is rt/live.py; the browser client is rt/live_client.html.
Everything here runs on Python 3.10 (JetPack 6) and needs no CUDA extension: PyTorch, OpenCV and numpy only.
"""
