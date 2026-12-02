"""Phase 5 P0: face restoration (forehead under bangs + face base without eyes/mouth/brows).

python scripts/restore_face.py --character hukseol_up3x_sel --methods telea,ns,pushpull,lama_anime,lama_big[,sd15]
Outputs under workspace/<char>/restoration/face/<method>/ :
  target.mask.png        region the face base should cover (estimated silhouette; NOT ground truth)
  generated.mask.png     pixels that were generated (target minus known skin)
  face_base.part.png     known original skin pixels (unchanged) + generated pixels  [full canvas]
  face_forehead.part.png original face part + generated pixels only under the bangs (eyes/mouth kept)
  compose_eyes_mouth.png face base + original eyes/mouth/brows
  compose_front.png      + original front/side hair, earrings (front view check)
  meta.json              method, timings, pixel counts, review_status=unreviewed, generated=true
and a comparison sheet previews/restore_face_compare.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import char_dir, models_dir, rel  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402
from app.image_processing.restore import (SpandrelInpainter, ellipse_from_contour, fill_ns, fill_pushpull,  # noqa: E402
                                          fill_telea, hull, merge_restored)


def m(cd, pid, refined=True):
    p = cd / "masks" / (f"{pid}.refined-mask.png" if refined else f"{pid}.mask.png")
    return np.array(Image.open(p)) > 0


def over(base, top):
    """alpha-over of two straight-alpha RGBA uint8 images."""
    b, t = base.astype(np.float32) / 255, top.astype(np.float32) / 255
    a = t[..., 3:4] + b[..., 3:4] * (1 - t[..., 3:4])
    rgb = (t[..., :3] * t[..., 3:4] + b[..., :3] * b[..., 3:4] * (1 - t[..., 3:4])) / np.maximum(a, 1e-6)
    return (np.dstack([rgb, a]) * 255).round().clip(0, 255).astype(np.uint8)


def part_of(rgba, mask):
    out = np.zeros_like(rgba)
    out[mask] = rgba[mask]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--methods", default="telea,ns,pushpull,lama_anime,lama_big")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cd = char_dir(a.character)
    rgba = load_rgba(find_original(a.character))
    H, W = rgba.shape[:2]
    face = m(cd, "face")
    eyes = m(cd, "eye_r") | m(cd, "eye_l")
    mouth, brows = m(cd, "mouth"), m(cd, "eyebrows")
    hair_front = m(cd, "hair_front") | m(cd, "hair_side_r") | m(cd, "hair_side_l")
    face_raw = m(cd, "face", refined=False)
    # known skin: face pixels not covered by anything above, solid alpha, eroded 1px (skip AA fringe)
    known = face & (rgba[..., 3] >= 200)
    known = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # keep only skin-coloured pixels as fill source (the parser face mask also contains thin dark
    # bang strands and outline pixels, which would otherwise be smeared into the forehead)
    lab = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    med = np.median(lab[known], axis=0)
    known &= np.linalg.norm(lab - med, axis=2) < 22
    # silhouette: ellipse fitted to the face contour BELOW the eye line (jaw/cheeks are not hidden);
    # the ellipse is only used ABOVE the eye line (forehead); below it the visible face hull is used.
    eye_y = int(np.nonzero(eyes)[0].mean())
    region = face_raw | eyes | mouth | brows
    ell = ellipse_from_contour(region, use_below_y=eye_y)
    ys, xs = np.nonzero(region)
    x_lo, x_hi = xs.min(), xs.max()
    lim = np.zeros_like(ell)
    lim[:eye_y + 1, x_lo:x_hi + 1] = True
    target = (ell & lim) | hull(region) | region
    gen_region = target & ~known
    # bang-tip strands the parser put into 'face': non-skin colour, above the eyes, away from eyes/brows
    skin_col = np.linalg.norm(lab - med, axis=2) < 22
    keep_out = cv2.dilate((eyes | brows).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    strand = face & ~skin_col & (np.arange(H)[:, None] < int(np.nonzero(eyes)[0].min())) & ~keep_out
    under_bangs = target & hair_front & ~region
    # crop for processing
    ty, tx = np.nonzero(target)
    pad = int(0.25 * max(np.ptp(tx), np.ptp(ty)))
    y0, y1, x0, x1 = max(0, ty.min() - pad), min(H, ty.max() + pad), max(0, tx.min() - pad), min(W, tx.max() + pad)
    crop_rgb = rgba[y0:y1, x0:x1, :3].copy()
    k = known[y0:y1, x0:x1]
    hole = ~k  # everything except known skin is unknown -> fills come only from skin
    face_part = part_of(rgba, face)
    eyes_mouth = part_of(rgba, eyes | mouth | brows)
    front = part_of(rgba, hair_front | m(cd, "earrings"))
    original_front = part_of(rgba, face | eyes | mouth | brows | hair_front | m(cd, "earrings"))
    root_out = cd / "restoration" / "face"
    results = []
    for meth in a.methods.split(","):
        t = time.perf_counter()
        extra = {}
        if meth == "telea":
            fill = fill_telea(crop_rgb, hole, 7)
        elif meth == "ns":
            fill = fill_ns(crop_rgb, hole, 7)
        elif meth == "pushpull":
            fill = fill_pushpull(crop_rgb, hole, known=k)
        elif meth.startswith("lama"):
            f = {"lama_anime": "anime-manga-big-lama.pt", "lama_big": "big-lama.pt"}[meth]
            inp = SpandrelInpainter(models_dir() / "inpaint" / f, a.device).load()
            fill = inp(crop_rgb, hole, pad=0, max_side=1024)
            extra = {"model_file": f, "load_s": round(inp.timings["load_s"], 2), "infer_s": round(inp.timings["infer_s"], 3)}
            try:
                import torch
                if inp.device == "cuda":
                    extra["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            except Exception:
                pass
            inp.unload()
        elif meth == "sd15":
            from app.image_processing.sd_inpaint import sd_inpaint
            fill, extra = sd_inpaint(crop_rgb, hole, prompt="anime girl face skin, smooth pale skin, forehead, clean, no hair",
                                     device=a.device)
        else:
            raise ValueError(meth)
        dt = time.perf_counter() - t
        full = rgba[..., :3].copy()
        full[y0:y1, x0:x1] = fill
        base, gen = merge_restored(face_part, full, target)   # every original face pixel kept as is
        forehead, gen_fh = merge_restored(face_part, full, under_bangs | (target & ~region & ~face))
        # clean variant: strand pixels moved OUT of the face layer (to front hair), their place generated
        base_clean, gen_clean = merge_restored(part_of(rgba, face & ~strand), full, target)
        hair_plus = part_of(rgba, hair_front | strand)
        comp_em = over(base, eyes_mouth)
        comp_front = over(comp_em, front)
        od = root_out / meth
        od.mkdir(parents=True, exist_ok=True)
        save = lambda arr, n: Image.fromarray(arr if arr.dtype != bool else arr.astype(np.uint8) * 255).save(od / n)  # noqa: E731
        save(target, "target.mask.png")
        save(gen, "generated.mask.png")
        save(base, "face_base.part.png")
        save(forehead, "face_forehead.part.png")
        save(comp_em, "compose_eyes_mouth.png")
        save(comp_front, "compose_front.png")
        save(base_clean, "face_base_clean.part.png")
        save(hair_plus, "hair_front_plus_strands.part.png")
        save(strand, "moved_strands.mask.png")
        save(gen_clean, "generated_clean.mask.png")
        clean_front = over(over(base_clean, eyes_mouth), over(hair_plus, part_of(rgba, m(cd, "earrings"))))
        save(clean_front, "compose_front_clean.png")
        # front view must equal the original wherever original front-view pixels exist (generated hidden underneath)
        # compare away from layer boundaries: semi-transparent edge pixels of eyes/hair already contain
        # blended skin colour in the flat original, so stacking them over new skin legitimately differs.
        a_top = np.maximum(eyes_mouth[..., 3], front[..., 3])
        edge = cv2.dilate(((a_top > 0) & (a_top < 250)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        vis = (original_front[..., 3] > 0) & ~edge
        diff = np.abs(comp_front[vis].astype(int) - original_front[vis].astype(int))
        edge_px = int(((original_front[..., 3] > 0) & edge).sum())
        meta = {"method": meth, "character": a.character, "generated": True,
                "review_status": "unreviewed",
                "note": "Generated pixels are NEW content (not the hidden original). Target silhouette is estimated (ellipse on jaw).",
                "process_s": round(dt, 3), "crop": [int(x0), int(y0), int(x1), int(y1)],
                "pixels": {"target": int(target.sum()), "generated": int(gen.sum()), "generated_under_bangs": int(gen_fh.sum()),
                           "known_skin": int(known.sum())},
                "front_view_vs_original": {"max_abs_diff": int(diff.max()) if diff.size else 0,
                                           "pixels_diff_gt_2": int((diff.max(axis=1) > 2).sum()),
                                           "excluded_semi_transparent_edge_pixels": edge_px},
                "original_face_pixels_unchanged": bool(np.array_equal(base[face], rgba[face])),
                "clean_variant": {"strand_pixels_moved_to_hair_front": int(strand.sum()),
                                  "generated": int(gen_clean.sum())}, **extra,
                "files": {n: rel(od / n) for n in ("target.mask.png", "generated.mask.png", "face_base.part.png",
                                                   "face_forehead.part.png", "compose_eyes_mouth.png", "compose_front.png")}}
        (od / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        results.append((meth, base_clean, over(base_clean, eyes_mouth), clean_front, meta))
        print(meth, json.dumps({k: meta[k] for k in ("process_s", "pixels", "front_view_vs_original", "original_face_pixels_unchanged")}))
    # comparison sheet: rows = original face part | face base | +eyes/mouth | +front hair ; columns = methods
    cy0, cy1, cx0, cx1 = y0, y1, x0, x1
    T = 360
    yy, xx = np.mgrid[:cy1 - cy0, :cx1 - cx0]
    chk = np.where(((xx // 12) + (yy // 12)) % 2, 205, 165).astype(np.uint8)
    chk = np.dstack([chk, chk, chk, np.full_like(chk, 255)])

    def tile(img):
        im = Image.fromarray(over(chk, img[cy0:cy1, cx0:cx1]))
        im.thumbnail((T, T))
        return im
    rows = ["face base (clean)", "+ eyes/mouth/brows", "+ front & side hair"]
    sheet = Image.new("RGB", (150 + (len(results) + 1) * (T + 6), 20 + len(rows) * (T + 6)), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    d.text((150, 4), "original (visible only)", fill=(255, 255, 0))
    for ri, rn in enumerate(rows):
        d.text((4, 20 + ri * (T + 6) + T // 2), rn, fill=(255, 255, 255))
    ref = [part_of(rgba, face), over(part_of(rgba, face), eyes_mouth), original_front]
    for ri in range(3):
        sheet.paste(tile(ref[ri]), (150, 20 + ri * (T + 6)))
    for ci, (meth, base, em, fr, meta) in enumerate(results, 1):
        X = 150 + ci * (T + 6)
        d.text((X, 4), f"{meth} ({meta['process_s']}s)", fill=(255, 255, 0))
        for ri, img in enumerate((base, em, fr)):
            sheet.paste(tile(img), (X, 20 + ri * (T + 6)))
    (cd / "previews").mkdir(exist_ok=True)
    sheet.save(cd / "previews" / "restore_face_compare.png")
    print("sheet", rel(cd / "previews" / "restore_face_compare.png"), sheet.size)


if __name__ == "__main__":
    main()
