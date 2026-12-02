"""Phase 5.2: part-movement check — gaps before vs after restoration (static images).

python scripts/move_test.py --character hukseol_up3x_sel
Uses parts/*.part.png in psd_layout order; restoration/selected.json (part_id -> restored part png) for the
'after' column. Writes previews/move_<preset>.png and previews/move_summary.json.
Gap = original visible (alpha>=128) pixel whose composite alpha drops below 64 after the move.
This is a crude translate/rotate preview, NOT Live2D deformation.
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
from app.config import PROJECT_ROOT, char_dir  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402

HEAD = ["face", "eye_r", "eye_l", "eyebrows", "mouth", "hair_front", "hair_side_r", "hair_side_l", "hair_ribbon", "earrings"]
# (name, parts, dx, dy in fraction of width/height, rotation deg, pivot: 'top'|'center')
PRESETS = [
    ("bangs_up", ["hair_front"], 0, -0.006, 0, "center"),
    ("side_hair_out", ["hair_side_r"], -0.006, 0, 0, "center"),
    ("back_hair_sway", ["hair_back"], 0.010, 0, 0, "center"),
    ("head_shift", HEAD, 0.010, 0.002, 2.0, "center"),
    ("arm_rotate", ["sleeve_r", "hand_r", "arm_r"], 0, 0, 4.0, "top"),
    ("wrist_move", ["hand_r"], 0.006, -0.002, 0, "center"),
    ("ribbon_move", ["ribbon_waist"], 0.004, 0.004, 0, "center"),
    ("frill_move", ["skirt_frill"], 0.006, 0, 0, "center"),
]


def order(layout):
    for it in layout:
        if "group" in it:
            yield from order(it["group"])
        else:
            yield it["part"]


def over(base, top):
    b, t = base.astype(np.float32) / 255, top.astype(np.float32) / 255
    a = t[..., 3:4] + b[..., 3:4] * (1 - t[..., 3:4])
    rgb = (t[..., :3] * t[..., 3:4] + b[..., :3] * b[..., 3:4] * (1 - t[..., 3:4])) / np.maximum(a, 1e-6)
    return (np.dstack([rgb, a]) * 255).round().clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--scale", type=float, default=0.5, help="render scale (speed)")
    a = ap.parse_args()
    cd = char_dir(a.character)
    spec = json.loads((cd / "prompts.json").read_text(encoding="utf-8"))
    sel_p = cd / "restoration" / "selected.json"
    sel = json.loads(sel_p.read_text(encoding="utf-8")) if sel_p.exists() else {}
    orig = load_rgba(find_original(a.character))
    H0, W0 = orig.shape[:2]
    W, H = int(W0 * a.scale), int(H0 * a.scale)
    rs = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)  # noqa: E731
    o = rs(orig)
    ids = list(order(spec["psd_layout"]))[::-1]  # bottom -> top
    parts = {pid: rs(np.array(Image.open(cd / "parts" / f"{pid}.part.png"))) for pid in ids}
    restored = {pid: rs(np.array(Image.open(PROJECT_ROOT / v["file"]))) for pid, v in sel.get("parts", {}).items()}
    if "_unassigned" not in ids and (cd / "parts" / "_unassigned.part.png").exists():
        parts["_unassigned"] = rs(np.array(Image.open(cd / "parts" / "_unassigned.part.png")))
        ids = ["_unassigned"] + ids
    summary = {}
    for name, moved, dx, dy, rot, piv in PRESETS:
        moved = [m for m in moved if m in parts]
        union = np.zeros((H, W), bool)
        for m in moved:
            union |= parts[m][..., 3] > 0
        ys, xs = np.nonzero(union)
        cx, cy = (xs.mean(), ys.min()) if piv == "top" else (xs.mean(), ys.mean())
        Mx = cv2.getRotationMatrix2D((float(cx), float(cy)), -rot, 1.0)
        Mx[0, 2] += dx * W
        Mx[1, 2] += dy * H
        cols = []
        for use_rest in (False, True):
            comp = np.zeros((H, W, 4), np.uint8)
            for pid in ids:
                img = restored.get(pid, parts[pid]) if use_rest else parts[pid]
                if pid in moved:
                    img = cv2.warpAffine(img, Mx, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
                comp = over(comp, img)
            gap = (o[..., 3] >= 128) & (comp[..., 3] < 64)
            cols.append((comp, gap))
        summary[name] = {"parts": moved, "gap_px_before": int(cols[0][1].sum()), "gap_px_after": int(cols[1][1].sum())}
        # crop around the moved parts
        pad = int(0.12 * max(np.ptp(xs), np.ptp(ys))) + 20
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
        yy, xx = np.mgrid[:y1 - y0, :x1 - x0]
        chk = np.where(((xx // 10) + (yy // 10)) % 2, 205, 165).astype(np.float32)[..., None]

        def show(img, gap=None):
            c = img[y0:y1, x0:x1]
            al = c[..., 3:4].astype(np.float32) / 255
            out = (c[..., :3] * al + chk * (1 - al)).astype(np.uint8)
            if gap is not None:
                out[gap[y0:y1, x0:x1]] = (255, 0, 255)
            return Image.fromarray(out)
        tiles = [("original", show(o)), (f"moved, no restoration (gap {summary[name]['gap_px_before']}px)", show(*cols[0])),
                 (f"moved, restored (gap {summary[name]['gap_px_after']}px)", show(*cols[1]))]
        tw = 520
        sc = tw / tiles[0][1].width
        th = int(tiles[0][1].height * sc)
        if th > 700:
            sc, th = 700 / tiles[0][1].height, 700
            tw = int(tiles[0][1].width * sc)
        sheet = Image.new("RGB", (3 * (tw + 6), th + 20), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        for i, (lab, im) in enumerate(tiles):
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (i * (tw + 6), 20))
            d.text((i * (tw + 6) + 3, 4), f"{name}: {lab}", fill=(255, 255, 0))
        sheet.save(cd / "previews" / f"move_{name}.png")
        print(name, summary[name])
    (cd / "previews" / "move_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
