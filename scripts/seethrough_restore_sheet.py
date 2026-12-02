"""Per-part restoration comparison: 기존 파츠(보이는 부분만) | 기존 복원 Phase 5 | See-through 혼합. Generated area outlined.

python scripts/seethrough_restore_sheet.py --base hukseol_up3x_sel --new hukseol_up3x_st
Uses <base>/restoration/selected.json and <new>/restoration/selected.json. Writes <new>/previews/st_restore_sheet.png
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
from seethrough_analyze import font  # noqa: E402

KO = {"face": "얼굴(앞머리 아래 이마)", "hair_back": "뒷머리", "body_top": "상의(리본 아래)", "skirt": "치마(리본 아래)",
      "leg_r": "오른 다리(치마 아래)", "leg_l": "왼 다리(치마 아래)", "arm_r": "오른팔(소매 안)", "arm_l": "왼팔(소매 안)", "neck": "목"}


def tile(rgba, gen, box, size):
    x0, y0, x1, y1 = box
    c = rgba[y0:y1, x0:x1]
    h, w = c.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    s = max(4, max(h, w) // 60)
    chk = np.where(((xx // s) + (yy // s)) % 2, 228, 196).astype(np.float32)[..., None]
    al = c[..., 3:4].astype(np.float32) / 255
    out = (c[..., :3] * al + chk * (1 - al)).astype(np.uint8)
    if gen is not None:
        g = gen[y0:y1, x0:x1].astype(np.uint8)
        k = max(2, max(h, w) // 250)
        edge = cv2.dilate(g, np.ones((k * 2 + 1, k * 2 + 1), np.uint8)) & ~g
        out[edge > 0] = (255, 200, 0)
    z = size / max(h, w)
    return Image.fromarray(out).resize((max(1, int(w * z)), max(1, int(h * z))), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="hukseol_up3x_sel")
    ap.add_argument("--new", default="hukseol_up3x_st")
    ap.add_argument("--size", type=int, default=420)
    a = ap.parse_args()
    nd, bd = char_dir(a.new), char_dir(a.base)
    sn = json.loads((nd / "restoration" / "selected.json").read_text(encoding="utf-8"))["parts"]
    sb = json.loads((bd / "restoration" / "selected.json").read_text(encoding="utf-8"))["parts"]
    load = lambda p: np.array(Image.open(PROJECT_ROOT / p))  # noqa: E731
    f = font(20)
    rows = []
    for pid, v in sn.items():
        if not v.get("generated_mask"):
            continue
        part = np.array(Image.open(nd / "parts" / f"{pid}.part.png"))
        st, stg = load(v["file"]), load(v["generated_mask"]) > 0
        ph = (load(sb[pid]["file"]), load(sb[pid]["generated_mask"]) > 0) if pid in sb and sb[pid].get("generated_mask") else None
        m = (st[..., 3] > 0) | (part[..., 3] > 0)
        if ph is not None:
            m |= ph[0][..., 3] > 0
        ys, xs = np.nonzero(m)
        pad = 10
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(m.shape[1], xs.max() + pad), min(m.shape[0], ys.max() + pad))
        cols = [("기존 파츠 (보이는 부분만)", tile(part, None, box, a.size))]
        if ph is not None:
            cols.append((f"기존 복원 Phase 5 ({sb[pid]['method']}) 생성 {int(ph[1].sum()):,}px", tile(ph[0], ph[1], box, a.size)))
        else:
            cols.append(("기존 복원 Phase 5: 없음(미선정/실패)", tile(part, None, box, a.size)))
        cols.append((f"See-through 혼합 생성 {int(stg.sum()):,}px", tile(st, stg, box, a.size)))
        tw = max(im.width for _, im in cols)
        th = max(im.height for _, im in cols)
        row = Image.new("RGB", (3 * (tw + 10) + 10, th + 70), (255, 255, 255))
        d = ImageDraw.Draw(row)
        d.text((10, 4), KO.get(pid, pid) + "   (노란 테두리 안 = 새로 생성된 부분)", fill=(10, 10, 10), font=font(22))
        for i, (lab, im) in enumerate(cols):
            d.text((10 + i * (tw + 10), 36), lab, fill=(60, 60, 60), font=f)
            row.paste(im, (10 + i * (tw + 10), 66))
        rows.append(row)
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height + 12 for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 12
    (nd / "previews").mkdir(exist_ok=True)
    sheet.save(nd / "previews" / "st_restore_sheet.png")
    print("rows", len(rows), sheet.size)


if __name__ == "__main__":
    main()
