"""Model comparison contact sheet: rows = parts, columns = runs. Each cell = crop around the
part's box with the mask tinted (cyan), outside dimmed, and prompt points drawn.

python scripts/compare_sheet.py --character hukseol [--runs a,b,c] [--parts p1,p2] [--out name.png]
"""
import argparse
import json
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
ap.add_argument("--runs")
ap.add_argument("--parts")
ap.add_argument("--cell", type=int, default=230)
ap.add_argument("--out", default="compare_models.png")
a = ap.parse_args()
cd = char_dir(a.character)
spec = json.loads((cd / "prompts.json").read_text(encoding="utf-8"))
runs = a.runs.split(",") if a.runs else sorted(p.name for p in (cd / "benchmarks").iterdir() if p.is_dir())
parts = [p for p in spec["parts"] if not a.parts or p["id"] in a.parts.split(",")]
rgba = load_rgba(find_original(a.character)).astype(np.float32)
al = rgba[..., 3:4] / 255
flat = rgba[..., :3] * al + 128 * (1 - al)
H, W = flat.shape[:2]
C, LH, TOP = a.cell, 16, 18
sheet = Image.new("RGB", (150 + C * len(runs), TOP + (C + LH) * len(parts)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for j, r in enumerate(runs):
    d.text((150 + j * C + 4, 3), r, fill=(255, 255, 0))
for i, p in enumerate(parts):
    x0, y0, x1, y1 = p.get("box") or [0, 0, W, H]
    m = max(x1 - x0, y1 - y0) * 0.15 + 8
    cx0, cy0 = int(max(0, x0 - m)), int(max(0, y0 - m))
    cx1, cy1 = int(min(W, x1 + m)), int(min(H, y1 + m))
    Y = TOP + i * (C + LH)
    d.text((4, Y + C // 2), p["id"], fill=(255, 255, 255))
    for j, r in enumerate(runs):
        mp = (cd / "masks" / f"{p['id']}.refined-mask.png") if r == "final" else \
            cd / "benchmarks" / r / f"{p['id']}.mask.png"
        X = 150 + j * C
        if not mp.exists():
            d.text((X + 6, Y + C // 2), "n/a", fill=(150, 150, 150))
            continue
        mk = np.array(Image.open(mp))[cy0:cy1, cx0:cx1] > 0
        crop = flat[cy0:cy1, cx0:cx1].copy()
        crop[~mk] *= 0.35
        crop[mk] = crop[mk] * 0.55 + np.array([0, 255, 220]) * 0.45
        im = Image.fromarray(crop.clip(0, 255).astype(np.uint8))
        s = C / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.NEAREST)
        sheet.paste(im, (X, Y))
        dd = ImageDraw.Draw(sheet)
        if not r.startswith("seethrough"):
            for pts, col in ((p.get("positive", []), (0, 255, 0)), (p.get("negative", []), (255, 40, 40))):
                for px, py in pts:
                    qx, qy = X + (px - cx0) * s, Y + (py - cy0) * s
                    if 0 <= px - cx0 < cx1 - cx0 and 0 <= py - cy0 < cy1 - cy0:
                        dd.ellipse([qx - 3, qy - 3, qx + 3, qy + 3], fill=col, outline=(0, 0, 0))
        d.text((X + 3, Y + C + 1), f"{int(mk.sum())}px", fill=(180, 180, 180))
out = cd / "previews" / a.out
sheet.save(out)
print(out, sheet.size)
