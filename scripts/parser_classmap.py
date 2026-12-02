"""Colour-coded See-through class map next to the original (overlapping classes: last wins).

python scripts/parser_classmap.py --character hukseol [--run seethrough_parser__cuda]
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
from app.segmentation.anime_parser import CLASSES  # noqa: E402

COLORS = [(230, 60, 90), (255, 160, 0), (255, 220, 170), (60, 160, 255), (0, 0, 0), (255, 120, 200), (200, 0, 255),
          (255, 255, 0), (255, 0, 0), (120, 255, 120), (0, 255, 200), (60, 90, 255), (255, 90, 0), (150, 60, 255),
          (0, 200, 80), (120, 80, 40), (128, 128, 128), (255, 255, 255), (0, 120, 120)]
ap = argparse.ArgumentParser()
ap.add_argument("--character", required=True)
ap.add_argument("--run", default="seethrough_parser__cuda")
a = ap.parse_args()
cd = char_dir(a.character)
rgba = load_rgba(find_original(a.character)).astype(np.float32)
al = rgba[..., 3:4] / 255
flat = (rgba[..., :3] * al + 60 * (1 - al))
lab = flat * 0.35
counts = {}
for c, col in zip(CLASSES, COLORS):
    p = cd / "benchmarks" / a.run / f"cls_{c}.mask.png"
    m = np.array(Image.open(p)) > 0
    counts[c] = int(m.sum())
    lab[m] = flat[m] * 0.35 + np.array(col) * 0.65
H, W = flat.shape[:2]
sheet = Image.new("RGB", (W * 2 + 170, H), (30, 30, 30))
sheet.paste(Image.fromarray(flat.astype(np.uint8)), (0, 0))
sheet.paste(Image.fromarray(lab.clip(0, 255).astype(np.uint8)), (W, 0))
d = ImageDraw.Draw(sheet)
for i, (c, col) in enumerate(zip(CLASSES, COLORS)):
    d.rectangle([W * 2 + 8, 10 + i * 22, W * 2 + 24, 26 + i * 22], fill=col)
    d.text((W * 2 + 30, 12 + i * 22), f"{c} {counts[c]}", fill=(230, 230, 230))
out = cd / "previews" / "parser_classes.png"
sheet.save(out)
print(out)
