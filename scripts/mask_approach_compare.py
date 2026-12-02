"""Phase 4.1: (1) original-res masks upscaled vs (2) masks regenerated on the upscaled working image.

python scripts/mask_approach_compare.py --character hukseol --scale 3
Writes workspace/<char>_up<s>x/previews/approach_<part>.png and approach_compare.json
Metrics (no ground truth -> no accuracy claim):
  iou_vs_regen   : agreement between approaches
  edge_align     : mean Sobel gradient magnitude of the working image ON the mask boundary
                   (higher = boundary sits on drawn edges)
  stair_ratio    : boundary length / smooth (approx-polygon) length; ~1 smooth, >1 jagged
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import char_dir  # noqa: E402

PARTS = ["hair_front", "hair_side_r", "hair_side_l", "face", "eye_r", "eye_l", "mouth", "hand_r",
         "ribbon_chest", "ribbon_waist", "skirt_frill"]


def boundary(m):
    return (m ^ cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)) & m


def stair(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    L = sum(cv2.arcLength(c, True) for c in cnts)
    S = sum(cv2.arcLength(cv2.approxPolyDP(c, 1.5, True), True) for c in cnts)
    return round(L / S, 3) if S else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--scale", type=int, required=True)
    a = ap.parse_args()
    s = a.scale
    src, wk = char_dir(a.character), char_dir(f"{a.character}_up{s}x")
    img = np.array(Image.open(wk / "original" / "001.png").convert("RGBA"))
    vis = img[..., 3] > 0
    al = img[..., 3:4].astype(np.float32) / 255
    flat = (img[..., :3] * al + 128 * (1 - al)).astype(np.uint8)
    g = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    H, W = vis.shape
    out = {}
    for pid in PARTS:
        m0 = np.array(Image.open(src / "masks" / f"{pid}.refined-mask.png")) > 0
        a1 = cv2.resize(m0.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) & vis
        a1b = (cv2.resize(m0.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5) & vis
        a2 = np.array(Image.open(wk / "masks" / f"{pid}.refined-mask.png")) > 0
        r = {}
        for name, m in (("1_upscaled_nearest", a1), ("1b_upscaled_smooth", a1b), ("2_regenerated", a2)):
            b = boundary(m)
            r[name] = {"pixels": int(m.sum()), "edge_align": round(float(grad[b].mean()), 2) if b.any() else None,
                       "stair_ratio": stair(m),
                       "iou_vs_regen": round(float((m & a2).sum() / max(1, (m | a2).sum())), 3)}
        out[pid] = r
        # visual: crop around union bbox, 3 columns with outline
        u = a1 | a2
        ys, xs = np.nonzero(u)
        pad = int(0.15 * max(np.ptp(xs), np.ptp(ys))) + 10
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
        cols = []
        for name, m, col in (("1 upscaled(nearest)", a1, (255, 60, 60)), ("1b upscaled(smooth)", a1b, (255, 160, 0)),
                             ("2 regenerated", a2, (0, 230, 255))):
            c = flat[y0:y1, x0:x1].astype(np.float32) * 0.85
            mm = m[y0:y1, x0:x1]
            c[mm] = c[mm] * 0.7 + np.array(col) * 0.3
            c[boundary(mm)] = col
            cols.append((name, Image.fromarray(c.clip(0, 255).astype(np.uint8))))
        tw = 600
        sc = tw / cols[0][1].width
        th = int(cols[0][1].height * sc)
        if th > 900:
            sc, th = 900 / cols[0][1].height, 900
            tw = int(cols[0][1].width * sc)
        sheet = Image.new("RGB", (3 * (tw + 6), th + 18), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        for i, (name, im) in enumerate(cols):
            sheet.paste(im.resize((tw, th), Image.NEAREST), (i * (tw + 6), 18))
            d.text((i * (tw + 6) + 3, 3), f"{pid}: {name}", fill=(255, 255, 0))
        sheet.save(wk / "previews" / f"approach_{pid}.png")
    (wk / "previews" / "approach_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'part':14s} {'IoU 1 vs 2':>10s} {'IoU 1b vs 2':>11s} | edge_align 1 / 1b / 2 | stair 1 / 1b / 2")
    for pid, r in out.items():
        e = [r[k]["edge_align"] for k in r]
        st = [r[k]["stair_ratio"] for k in r]
        print(f"{pid:14s} {r['1_upscaled_nearest']['iou_vs_regen']:10.3f} {r['1b_upscaled_smooth']['iou_vs_regen']:11.3f} | "
              f"{e[0]:6} {e[1]:6} {e[2]:6} | {st[0]} {st[1]} {st[2]}")


if __name__ == "__main__":
    main()
