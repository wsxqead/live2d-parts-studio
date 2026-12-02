"""Phase 5.1: split an extracted eye part into rig sub-layers by colour/position rules (no AI).

python scripts/eye_split.py --character hukseol_up3x_sel
Outputs workspace/<char>/eyesplit/<eye>/<layer>.part.png (+ masks) and previews/eye_split.png
Layers: white, iris, pupil, highlight, lash_upper, lash_lower, other  (+ iris_full = iris completed
behind the eyelid as an ellipse, white_full = white with the iris area filled; both contain GENERATED pixels).
These are heuristic splits for feasibility only; thresholds are relative (percentiles per eye).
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
from app.config import char_dir, rel  # noqa: E402
from app.image_processing.restore import fill_pushpull, merge_restored  # noqa: E402

COL = {"white": (240, 240, 240), "iris": (255, 60, 60), "pupil": (40, 40, 200), "highlight": (255, 255, 0),
       "lash_upper": (0, 200, 0), "lash_lower": (0, 200, 200), "other": (160, 80, 160)}


def largest(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    return lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))


def split_eye(part):
    a = part[..., 3]
    vis = a > 0
    lab = cv2.cvtColor(part[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    C = np.hypot(A, B)
    Lv, Cv = L[vis], C[vis]
    dark = vis & (L < np.percentile(Lv, 22))
    bright = vis & (L > np.percentile(Lv, 97))
    chroma_hi = vis & (C > np.percentile(Cv, 55)) & ~dark
    # iris = largest saturated blob (+ dark pupil and highlights inside its hull)
    iris_core = largest(cv2.morphologyEx(chroma_hi.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
    cnts, _ = cv2.findContours(iris_core.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = np.zeros_like(a)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
    hull = hull.astype(bool)
    pupil = largest(dark & hull) if (dark & hull).any() else np.zeros_like(vis)
    highlight = bright & cv2.dilate(hull.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    iris = hull & vis & ~pupil & ~highlight & ~(dark & ~pupil)
    cy = np.nonzero(hull)[0].mean()
    lash = dark & ~hull
    ys = np.arange(part.shape[0])[:, None]
    lash_upper = lash & (ys < cy)
    lash_lower = lash & (ys >= cy)
    white = vis & ~hull & ~lash & (L > np.percentile(Lv, 55)) & (C < np.percentile(Cv, 60))
    other = vis & ~(iris | pupil | highlight | lash_upper | lash_lower | white)
    layers = {"white": white, "iris": iris, "pupil": pupil, "highlight": highlight,
              "lash_upper": lash_upper, "lash_lower": lash_lower, "other": other}
    # iris completed behind eyelid: ellipse fitted to iris+pupil+highlight contour
    core = iris | pupil | highlight
    pts = np.vstack(cv2.findContours(core.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]).reshape(-1, 2)
    ell = np.zeros_like(a)
    if len(pts) >= 5:
        cv2.ellipse(ell, cv2.fitEllipse(pts.astype(np.float32)), 1, -1)
    return layers, ell.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    a = ap.parse_args()
    cd = char_dir(a.character)
    rows = []
    summary = {}
    for eid in ("eye_r", "eye_l"):
        meta = json.loads((cd / "parts" / f"{eid}.json").read_text(encoding="utf-8"))
        b = meta["bbox"]
        pad = 12
        full = np.array(Image.open(cd / "parts" / f"{eid}.part.png"))
        y0, x0 = max(0, b["y"] - pad), max(0, b["x"] - pad)
        part = full[y0:b["y"] + b["height"] + pad, x0:b["x"] + b["width"] + pad]
        layers, iris_ell = split_eye(part)
        od = cd / "eyesplit" / eid
        od.mkdir(parents=True, exist_ok=True)
        info = {"bbox_in_canvas": [int(x0), int(y0)], "pixels": {}}
        for n, mk in layers.items():
            p = np.zeros_like(part)
            p[mk] = part[mk]
            Image.fromarray(p).save(od / f"{n}.part.png")
            info["pixels"][n] = int(mk.sum())
        # generated: full iris (for gaze movement) and white with iris hole filled
        iris_src = part.copy()
        known_iris = layers["iris"] | layers["pupil"] | layers["highlight"]
        filled = fill_pushpull(part[..., :3], iris_ell & ~known_iris, known=known_iris)
        iris_full, gen_i = merge_restored(np.where(known_iris[..., None], part, 0).astype(np.uint8), filled, iris_ell)
        Image.fromarray(iris_full).save(od / "iris_full.part.png")
        wk = layers["white"]
        eye_area = part[..., 3] > 0
        filled_w = fill_pushpull(part[..., :3], eye_area & ~wk, known=wk)
        white_full, gen_w = merge_restored(np.where(wk[..., None], part, 0).astype(np.uint8), filled_w,
                                           eye_area & ~(layers["lash_upper"] | layers["lash_lower"]))
        Image.fromarray(white_full).save(od / "white_full.part.png")
        info["generated_pixels"] = {"iris_full": int(gen_i.sum()), "white_full": int(gen_w.sum())}
        info["files"] = {p.stem: rel(p) for p in od.glob("*.png")}
        (od / "split.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        summary[eid] = info["pixels"] | {"generated": info["generated_pixels"]}
        lab_img = np.zeros_like(part[..., :3])
        for n, mk in layers.items():
            lab_img[mk] = COL[n]
        rows.append((eid, part, lab_img, layers, iris_full, white_full))
    # sheet
    S = 3
    tiles = []
    for eid, part, lab_img, layers, iris_full, white_full in rows:
        h, w = part.shape[:2]
        chk = np.where(((np.mgrid[:h, :w][0] // 6) + (np.mgrid[:h, :w][1] // 6)) % 2, 200, 150).astype(np.float32)[..., None]

        def on(img):
            al = img[..., 3:4].astype(np.float32) / 255
            return (img[..., :3] * al + chk * (1 - al)).astype(np.uint8)
        cells = [("eye", on(part)), ("label map", lab_img)] + \
                [(n, on(np.where(mk[..., None], part, 0).astype(np.uint8))) for n, mk in layers.items() if n != "other"] + \
                [("iris_full (gen)", on(iris_full)), ("white_full (gen)", on(white_full))]
        tiles.append((eid, cells))
    cw = max(c[1].shape[1] for _, cells in tiles for c in cells) * S
    ch = max(c[1].shape[0] for _, cells in tiles for c in cells) * S
    ncol = max(len(c) for _, c in tiles)
    sheet = Image.new("RGB", (ncol * (cw + 4), len(tiles) * (ch + 18)), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    for r, (eid, cells) in enumerate(tiles):
        for c, (name, img) in enumerate(cells):
            im = Image.fromarray(img).resize((img.shape[1] * S, img.shape[0] * S), Image.NEAREST)
            sheet.paste(im, (c * (cw + 4), r * (ch + 18) + 16))
            d.text((c * (cw + 4) + 2, r * (ch + 18) + 2), f"{eid}:{name}", fill=(255, 255, 0))
    sheet.save(cd / "previews" / "eye_split.png")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
