"""Unit checks of rv/live/semantics.py (CPU, a few seconds, no download):

  python tests/live_semantics_unit.py

  lane markings  the synthetic street's road, given WITHOUT its paint (as a Cityscapes network labels it: paint is
                 road): lane_markings() must find the paint (precision / recall against the true marking pixels)
  class mapping  a Hugging Face config's id2label -> our classes; logits -> classes and confidence; the YOLO codes
                 of the moving classes
  schedule       SemanticStage.select: with 1 camera per frame, the main camera every other frame and the others in
                 turn; with more, the main camera always
  noise          corrupt(): the share of pixels it changes
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rv.live.camera import mount_to_T  # noqa: E402
from rv.live.semantics import (CITYSCAPES, SEM, SemanticStage, code_lut, corrupt, lane_markings,  # noqa: E402
                               logits_to_sem, train_id_lut)
from rv.live.synthetic import SyntheticSource, SyntheticWorld  # noqa: E402

OK = [True]


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    OK[0] &= bool(cond)


def main():
    torch.set_grad_enabled(False)
    world = SyntheticWorld()
    src = SyntheticSource("front", world, mount_to_T(x=1.9, z=1.4, pitch=4), size=(518, 294))
    tp = fp = fn = 0
    for t in (0.5, 1.7, 3.1, 4.4, 6.0):
        rgb, z, lab, sem, _ = src.render_at(t)
        given = np.where(sem == SEM["lane_marking"], SEM["road"], sem)                 # a network's view: paint = road
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        out = lane_markings(x, torch.from_numpy(given)[None])[0].numpy()
        found, true = out == SEM["lane_marking"], sem == SEM["lane_marking"]
        tp += int((found & true).sum())
        fp += int((found & ~true).sum())
        fn += int((~found & true).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    check(prec > 0.9 and rec > 0.6, f"lane markings found on the road: precision {prec * 100:.1f} %, recall "
          f"{rec * 100:.1f} % ({tp + fn:,} paint pixels; the far, thin paint is below a pixel)")
    hf_names = {i: n.replace("_", " ") for i, n in enumerate(CITYSCAPES)}               # "traffic light", ...
    lut = train_id_lut(hf_names)
    check([int(v) for v in lut] == [SEM[n] for n in CITYSCAPES], "a Hugging Face id2label maps onto our classes")
    logits = torch.full((1, 19, 4, 4), -5.0)
    logits[0, CITYSCAPES.index("building"), :, :2] = 5.0
    logits[0, CITYSCAPES.index("sky"), :, 2:] = 5.0
    cls, conf = logits_to_sem(logits, (8, 8), lut)
    check(cls[0, 0, 0] == SEM["building"] and cls[0, 0, -1] == SEM["sky"] and float(conf.min()) > 0.5,
          "logits -> classes at the output size, with confidence")
    cl = code_lut()
    check(int(cl[SEM["car"]]) == 4 and int(cl[SEM["bicycle"]]) == 3 and int(cl[SEM["road"]]) == 0 and
          int(cl[SEM["rider"]]) == 2, "moving classes -> rv/segment.py class codes (the tracker's vote)")
    st = SemanticStage(None, (512, 256), per_frame=1)
    seq = [st.select(5) for _ in range(8)]
    check(seq[::2] == [[0]] * 4 and [s[0] for s in seq[1::2]] == [1, 2, 3, 4],
          f"1 camera per frame of 5: {seq}")
    st = SemanticStage(None, (512, 256), per_frame=3)
    seq = [st.select(7) for _ in range(3)]
    check(all(s[0] == 0 and len(s) == 3 for s in seq) and sorted({c for s in seq for c in s[1:]}) == [1, 2, 3, 4, 5, 6],
          f"3 cameras per frame of 7: {seq}")
    rgb, z, lab, sem, _ = src.render_at(2.0)
    changed = float(np.mean(corrupt(sem, 0.15, np.random.default_rng(0)) != sem))
    check(0.05 < changed < 0.3, f"corrupt(p=0.15) changes {changed * 100:.1f} % of the pixels")
    print("PASS" if OK[0] else "FAILED")
    sys.exit(0 if OK[0] else 1)


if __name__ == "__main__":
    main()
