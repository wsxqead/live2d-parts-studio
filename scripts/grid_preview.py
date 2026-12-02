"""Make a downscaled preview with an original-pixel coordinate grid (prompt authoring aid).

python scripts/grid_preview.py --character hukseol [--region x0,y0,x1,y1] [--step 100] [--out name.png]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import char_dir  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--character", required=True)
ap.add_argument("--region")
ap.add_argument("--step", type=int, default=100)
ap.add_argument("--max", type=int, default=1400)
ap.add_argument("--out", default="grid.png")
a = ap.parse_args()
rgba = load_rgba(find_original(a.character))
H, W = rgba.shape[:2]
x0, y0, x1, y1 = map(int, a.region.split(",")) if a.region else (0, 0, W, H)
crop = rgba[y0:y1, x0:x1].astype(np.float32)
al = crop[..., 3:4] / 255
flat = (crop[..., :3] * al + 128 * (1 - al)).astype(np.uint8)
s = a.max / max(flat.shape[:2])  # may upscale small regions for inspection (preview only)
im = Image.fromarray(flat).resize((int(flat.shape[1] * s), int(flat.shape[0] * s)), Image.LANCZOS)
d = ImageDraw.Draw(im)
for gx in range((x0 // a.step + 1) * a.step, x1, a.step):
    X = (gx - x0) * s
    d.line([(X, 0), (X, im.height)], fill=(0, 255, 255) if gx % (a.step * 5) else (255, 0, 255), width=1)
    d.text((X + 2, 2), str(gx), fill=(255, 255, 0))
for gy in range((y0 // a.step + 1) * a.step, y1, a.step):
    Y = (gy - y0) * s
    d.line([(0, Y), (im.width, Y)], fill=(0, 255, 255) if gy % (a.step * 5) else (255, 0, 255), width=1)
    d.text((2, Y + 2), str(gy), fill=(255, 255, 0))
out = char_dir(a.character) / "previews" / a.out
im.save(out)
print(out, "scale", s, "size", W, H)
