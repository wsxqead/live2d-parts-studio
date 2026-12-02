"""Production-view comparison: move parts and compare the three ways of filling what appears behind them.

python scripts/seethrough_move_sheet.py --base hukseol_up3x_sel --new hukseol_up3x_st

Columns per movement:  원본 | 기존 파츠만 (빈 곳=분홍) | 기존 복원 Phase 5 (base selected.json) | See-through 혼합 (new selected.json)
Writes <new>/previews/st_move_sheet.png and st_move_summary.json. Same crude translate/rotate as move_test.py
(not Live2D deformation). Gap = original visible pixel whose composite alpha drops below 64.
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
sys.path.insert(0, str(ROOT / "scripts"))
from app.config import PROJECT_ROOT, char_dir  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402
from move_test import HEAD, order, over  # noqa: E402
from seethrough_analyze import font  # noqa: E402

PRESETS = [  # (name, label, parts, dx, dy, rot, pivot) -- larger than move_test so the effect is visible
    ("bangs_up", "앞머리 올리기", ["hair_front"], 0, -0.010, 0, "center"),
    ("back_hair_sway", "뒷머리 흔들기", ["hair_back"], 0.015, 0, 0, "center"),
    ("head_shift", "고개 돌리기(이동+회전)", HEAD, 0.012, 0.002, 3.0, "center"),
    ("arm_rotate", "팔 들기(회전)", ["sleeve_r", "hand_r", "arm_r"], 0, 0, 6.0, "top"),
    ("ribbon_move", "허리 리본 흔들기", ["ribbon_waist"], 0.006, 0.006, 0, "center"),
    ("skirt_sway", "치마 흔들기", ["skirt", "skirt_frill", "skirt_drape", "ribbon_waist"], 0.008, 0, 1.5, "top"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="hukseol_up3x_sel")
    ap.add_argument("--new", default="hukseol_up3x_st")
    ap.add_argument("--scale", type=float, default=0.25)
    a = ap.parse_args()
    nd, bd = char_dir(a.new), char_dir(a.base)
    spec = json.loads((nd / "prompts.json").read_text(encoding="utf-8"))
    O = load_rgba(find_original(a.new))
    H0, W0 = O.shape[:2]
    W, H = int(W0 * a.scale), int(H0 * a.scale)
    rs = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)  # noqa: E731
    o = rs(O)
    ids = list(order(spec["psd_layout"]))[::-1]
    parts = {p: rs(np.array(Image.open(nd / "parts" / f"{p}.part.png"))) for p in ids}
    if (nd / "parts" / "_unassigned.part.png").exists():
        parts["_unassigned"] = rs(np.array(Image.open(nd / "parts" / "_unassigned.part.png")))
        ids = ["_unassigned"] + ids

    def sel(d):
        s = json.loads((d / "restoration" / "selected.json").read_text(encoding="utf-8"))
        return {p: rs(np.array(Image.open(PROJECT_ROOT / v["file"]))) for p, v in s["parts"].items()}
    variants = [("기존 파츠만", {}), ("기존 복원(Phase 5)", sel(bd)), ("See-through 혼합", sel(nd))]

    chk = None
    rows, summary = [], {}
    f = font(20)
    for name, lab, moved, dx, dy, rot, piv in PRESETS:
        moved = [m for m in moved if m in parts]
        union = np.zeros((H, W), bool)
        for m in moved:
            union |= parts[m][..., 3] > 0
        ys, xs = np.nonzero(union)
        cx, cy = (xs.mean(), ys.min()) if piv == "top" else (xs.mean(), ys.mean())
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), -rot, 1.0)
        M[0, 2] += dx * W
        M[1, 2] += dy * H
        pad = int(0.15 * max(np.ptp(xs), np.ptp(ys))) + 15
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
        yy, xx = np.mgrid[:y1 - y0, :x1 - x0]
        chk = np.where(((xx // 8) + (yy // 8)) % 2, 225, 195).astype(np.float32)[..., None]

        def show(img, gap=None):
            c = img[y0:y1, x0:x1]
            al = c[..., 3:4].astype(np.float32) / 255
            out = (c[..., :3] * al + chk * (1 - al)).astype(np.uint8)
            if gap is not None:
                out[gap[y0:y1, x0:x1]] = (255, 0, 200)
            return out
        tiles = [("원본", show(o))]
        summary[name] = {"label": lab, "parts": moved}
        for vlab, rest in variants:
            comp = np.zeros((H, W, 4), np.uint8)
            for pid in ids:
                img = rest.get(pid, parts[pid])
                if pid in moved:
                    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
                comp = over(comp, img)
            gap = (o[..., 3] >= 128) & (comp[..., 3] < 64)
            summary[name][vlab] = int(gap.sum() / a.scale ** 2)  # in working-image pixels (approx.)
            tiles.append((f"{vlab}\n빈 곳 {summary[name][vlab]:,}px", show(comp, gap)))
        th = 380
        z = th / tiles[0][1].shape[0]
        tw = int(tiles[0][1].shape[1] * z)
        row = Image.new("RGB", (4 * (tw + 8) + 8, th + 64), (255, 255, 255))
        d = ImageDraw.Draw(row)
        for i, (t, im) in enumerate(tiles):
            row.paste(Image.fromarray(im).resize((tw, th), Image.LANCZOS), (8 + i * (tw + 8), 60))
            d.text((8 + i * (tw + 8), 4), (lab + " · " if i == 0 else "") + t, fill=(20, 20, 20), font=f)
        rows.append(row)
        print(name, {k: v for k, v in summary[name].items() if k != "parts"})
    Wm = max(r.width for r in rows)
    sheet = Image.new("RGB", (Wm, sum(r.height + 10 for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 10
    (nd / "previews").mkdir(exist_ok=True)
    sheet.save(nd / "previews" / "st_move_sheet.png")
    (nd / "previews" / "st_move_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
