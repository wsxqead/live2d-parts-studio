"""Side-by-side crops of upscale candidates at the SAME display scale.

python scripts/upscale_compare.py --character hukseol --candidates "lanczos:4,realesrgan-anime6b:4" [--prep bleed] [--alpha lanczos]
For every review region writes workspace/<char>/upscale/compare/<char>__<region>__x<shown>.png
Columns: original (nearest, shows real pixels) | each candidate. Each crop is shown so that 1 original px = DISPLAY px.
'edge' regions are composited on white | black to expose fringes.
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

REGIONS = {  # original-pixel boxes x0,y0,x1,y1
    "hukseol": {
        "full": [0, 0, 1049, 1500], "face": [440, 70, 615, 245], "eyes": [458, 130, 595, 185],
        "mouth_chin": [490, 180, 565, 240], "bangs_strands": [420, 60, 530, 170], "hair_thin": [150, 380, 330, 560],
        "hand": [190, 670, 310, 830], "ribbon_metal": [395, 510, 515, 630], "chest_bow_star": [485, 240, 570, 335],
        "frill": [560, 630, 790, 775], "shoes": [400, 1190, 670, 1480], "edge_hair": [800, 300, 980, 480],
    },
    "baekseol": {
        "full": [0, 0, 1049, 1500], "face": [450, 70, 610, 250], "eyes": [462, 135, 598, 185],
        "mouth_chin": [495, 185, 565, 245], "bangs_strands": [440, 40, 560, 160], "hair_thin": [100, 360, 300, 560],
        "hand": [160, 670, 260, 790], "ribbon_metal": [470, 470, 560, 545], "chest_bow_star": [490, 245, 580, 340],
        "frill": [430, 680, 720, 790], "shoes": [410, 1260, 640, 1480], "edge_hair": [880, 320, 1049, 520],
    },
}


def checker(h, w, s=8):
    yy, xx = np.mgrid[:h, :w]
    return np.where(((xx // s) + (yy // s)) % 2, 205, 160).astype(np.float32)[..., None].repeat(3, 2)


def comp(rgba, bg):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3].astype(np.float32) * a + bg * (1 - a)).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--candidates", required=True, help="method:scale,...")
    ap.add_argument("--prep", default="bleed")
    ap.add_argument("--alpha", default="lanczos")
    ap.add_argument("--display", type=int, default=0, help="display px per original px (0 = auto per region)")
    ap.add_argument("--regions")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ch = a.character
    up_dir = char_dir(ch) / "upscale"
    orig = load_rgba(find_original(ch))
    cands = []
    for c in a.candidates.split(","):
        m, s = c.split(":")
        prep, alpha, fix = a.prep, a.alpha, ""
        if s.endswith("!"):                # method:4!  -> the __opaquefix variant
            s, fix = s[:-1], "__opaquefix"
        if "#" in s:                       # method:4#model -> override alpha mode
            s, alpha = s.split("#")
        if "@" in s:                       # method:4@naive -> override rgb prep
            s, prep = s.split("@")
        f = up_dir / f"{ch}__{m}__x{s}__{prep}__alpha-{alpha}{fix}.png"
        label = f"{m} x{s} ({prep}, a:{alpha}{', opaquefix' if fix else ''})"
        cands.append((label, int(s), np.array(Image.open(f).convert("RGBA"))))
    out_dir = up_dir / "compare"
    out_dir.mkdir(exist_ok=True)
    regs = dict(REGIONS[ch])
    # edge_auto: the 160x160 window with the most semi-transparent edge pixels (32<=a<=224)
    import cv2
    band = ((orig[..., 3] >= 32) & (orig[..., 3] <= 224)).astype(np.float32)
    dens = cv2.boxFilter(band, -1, (160, 160), normalize=False)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    H0, W0 = band.shape
    ex0, ey0 = int(np.clip(cx - 80, 0, W0 - 160)), int(np.clip(cy - 80, 0, H0 - 160))
    regs["edge_auto"] = [ex0, ey0, ex0 + 160, ey0 + 160]
    names = a.regions.split(",") if a.regions else list(regs)
    for rn in names:
        x0, y0, x1, y1 = regs[rn]
        w, h = x1 - x0, y1 - y0
        D = a.display or max(1, min(8, 900 // max(w, h)))
        if rn == "full":
            D = 1
        backs = [("white", 255.0), ("black", 0.0)] if rn.startswith("edge") else [("checker", None)]
        cols = [("original (nearest)", 1, orig)] + cands
        W, H = w * D, h * D
        sheet = Image.new("RGB", (len(cols) * (W + 6), len(backs) * (H + 18) + 4), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        for bi, (bn, bv) in enumerate(backs):
            for ci, (label, s, img) in enumerate(cols):
                crop = img[y0 * s:y1 * s, x0 * s:x1 * s]
                bg = checker(crop.shape[0], crop.shape[1]) if bv is None else np.full((*crop.shape[:2], 3), bv, np.float32)
                im = Image.fromarray(comp(crop, bg))
                im = im.resize((W, H), Image.NEAREST if s < D or rn == "full" and s == 1 else Image.LANCZOS)
                X, Y = ci * (W + 6), bi * (H + 18) + 16
                sheet.paste(im, (X, Y))
                d.text((X + 3, Y - 14), f"{label} [{bn}]" if len(backs) > 1 else label, fill=(255, 255, 0))
        p = out_dir / f"{ch}__{rn}{a.tag}.png"
        sheet.save(p)
        print(p.name, sheet.size, f"1 orig px = {D} display px")


if __name__ == "__main__":
    main()
