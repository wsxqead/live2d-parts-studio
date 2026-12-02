"""Load each backend on a device, segment a synthetic disc, report IoU. One model at a time."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.segmentation.backends import MODELS, create  # noqa: E402
from app.segmentation.base import Prompt  # noqa: E402

device = sys.argv[1] if len(sys.argv) > 1 else "auto"
img = np.full((768, 512, 3), 235, np.uint8)
yy, xx = np.mgrid[:768, :512]
disc = (xx - 256) ** 2 + (yy - 300) ** 2 < 120 ** 2
img[disc] = (40, 40, 60)
for name in MODELS:
    t = time.perf_counter()
    s = create(name, device).load()
    s.set_image(img, "smoke")
    c = s.predict(Prompt(positive=[[256, 300]]))[0]
    iou = (c.mask & disc).sum() / (c.mask | disc).sum()
    print(f"{name:14s} {s.device:4s} load={s.timings['load_s']:.2f}s total={time.perf_counter()-t:.2f}s IoU={iou:.3f}")
    s.unload()
