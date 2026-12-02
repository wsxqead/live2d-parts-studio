"""Overview of exported parts: original | layer map (unassigned = bright red) | part thumbnails on checker.

python scripts/parts_overview.py --character hukseol
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import PROJECT_ROOT, char_dir  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--character", required=True)
ap.add_argument("--thumb", type=int, default=190)
a = ap.parse_args()
cd = char_dir(a.character)
rgba = load_rgba(find_original(a.character)).astype(np.float32)
H, W = rgba.shape[:2]
al = rgba[..., 3:4] / 255
flat = rgba[..., :3] * al + 60 * (1 - al)
metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((cd / "parts").glob("*.json"))]
metas = [m for m in metas if m.get("in_psd") or m["part_id"] == "_unassigned"]
rng = np.random.default_rng(3)
lab = flat * 0.25
for m in metas:
    mk = np.array(Image.open(PROJECT_ROOT / m["files"].get("refined_mask", m["files"]["mask"]))) > 0
    col = np.array([255, 0, 0]) if m["part_id"] == "_unassigned" else rng.integers(60, 230, 3)
    lab[mk] = flat[mk] * 0.3 + col * 0.7
T = a.thumb
cols = 6
rows = (len(metas) + cols - 1) // cols
sheet = Image.new("RGB", (W * 2 + cols * T, max(H, rows * (T + 16))), (30, 30, 30))
sheet.paste(Image.fromarray(flat.astype(np.uint8)), (0, 0))
sheet.paste(Image.fromarray(lab.clip(0, 255).astype(np.uint8)), (W, 0))
d = ImageDraw.Draw(sheet)
d.text((W + 8, 8), "layer map (red = unassigned)", fill=(255, 255, 0))
yy, xx = np.mgrid[:T, :T]
checker = np.where(((xx // 8) + (yy // 8)) % 2, 200, 150).astype(np.uint8)
for i, m in enumerate(metas):
    part = Image.open(PROJECT_ROOT / m["files"]["part"]).convert("RGBA")
    if m["bbox"]:
        b = m["bbox"]
        part = part.crop((b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]))
    part.thumbnail((T - 8, T - 8))
    cell = Image.fromarray(np.stack([checker] * 3, -1)).convert("RGBA")
    cell.alpha_composite(part, ((T - part.width) // 2, (T - part.height) // 2))
    X, Y = W * 2 + (i % cols) * T, (i // cols) * (T + 16)
    sheet.paste(cell.convert("RGB"), (X, Y))
    d.text((X + 3, Y + T + 1), f"{m['part_id']} {m.get('grade') or ''}", fill=(230, 230, 230))
out = cd / "previews" / "parts_overview.png"
sheet.save(out)
print(out, sheet.size)
