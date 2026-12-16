"""Masks of things that move (vehicles, people, bikes) with YOLO instance segmentation. Static world goes into the
fused memory; masked pixels are drawn only live (no memory), so moving cars never smear or leave ghosts.

The masks are class codes, not just 0/1: 0 = static, 1 = dynamic of unknown class (masks cached before the codes
existed), 2.. = the COCO class YOLO saw there (CODE_NAMES). Anything that only needs "dynamic or not" keeps working
with `mask > 0`; tools/track_objects.py uses the codes to tell cars, trucks, buses and two-wheelers apart."""
import numpy as np

# COCO ids: person, bicycle, car, motorcycle, bus, train, truck
DYNAMIC = [0, 1, 2, 3, 5, 6, 7]
CODE_NAMES = ["static", "dynamic", "person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]
CODE_OF_COCO = {0: 2, 1: 3, 2: 4, 3: 5, 5: 6, 6: 7, 7: 8}
CODE = {n: k for k, n in enumerate(CODE_NAMES)}
MASK_FORMAT = "yolo-classes-v1"          # written next to cached masks (rv/depth.py) so old 0/1 caches are rebuilt


class Segmenter:
    def __init__(self, weights="yolo11x-seg.pt", device="cuda", conf=0.25, imgsz=1024, half=False):
        """imgsz: inference size (int, or (h, w) for a TensorRT engine built at that size); the live mode feeds
        small images (rt/live.py), the offline pipeline 1024."""
        from ultralytics import YOLO
        self.model = YOLO(weights, task="segment")
        self.device, self.conf, self.imgsz, self.half = device, conf, imgsz, half

    def masks(self, images, out_hw, batch=16, dilate=5):
        """images: list of RGB uint8. Returns uint8 class-code masks (N, h, w) at out_hw (see CODE_NAMES).
        Where instances overlap (a rider on a bike) the more confident one wins."""
        import cv2
        h, w = out_hw
        out = np.zeros((len(images), h, w), np.uint8)
        k = np.ones((dilate, dilate), np.uint8) if dilate else None
        for s in range(0, len(images), batch):
            chunk = [im[..., ::-1] for im in images[s:s + batch]]          # ultralytics expects BGR arrays
            res = self.model.predict(chunk, imgsz=self.imgsz, conf=self.conf, classes=DYNAMIC, device=self.device,
                                     verbose=False, retina_masks=True, half=self.half)   # masks at the input size
            for j, r in enumerate(res):
                if r.masks is None or not len(r.masks.data):
                    continue
                md = r.masks.data.float().cpu().numpy()                   # (n, H, W) of the input image
                cls = r.boxes.cls.int().cpu().numpy()
                conf = r.boxes.conf.float().cpu().numpy()
                lab = out[s + j]
                for q in np.argsort(conf):                                # least confident first: the best one wins
                    m = cv2.resize(md[q], (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
                    if k is not None:
                        m = cv2.dilate(m.astype(np.uint8), k) > 0
                    lab[m] = CODE_OF_COCO.get(int(cls[q]), CODE["dynamic"])
        return out
