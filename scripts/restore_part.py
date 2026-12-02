"""Phase 5 P1/P2: generic occluded-region restoration jobs on the selected working image.

python scripts/restore_part.py --character hukseol_up3x_sel --jobs hair_back,body_under_ribbon --methods pushpull,lama_big,sd15
Each job: layer = part that receives generated pixels; target = expression of masks (where the layer
should exist when other parts move); known = pixels used as fill source (default: the layer itself).
Expression names: M('id') refined mask, R('id') raw mask, H(m) convex hull, D(m,r) dilate, C(m,r) closing,
E(m,r) erode, UP(m, frac) extend mask upward by frac of its height, plus & | ~.
Outputs: workspace/<char>/restoration/<job>/<method>/{target.mask.png, generated.mask.png, <layer>.restored.part.png, meta.json}
         previews/restore_<job>.png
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
from app.image_processing.restore import SpandrelInpainter, fill_pushpull, fill_telea, hull, merge_restored  # noqa: E402

JOBS = {
    # back hair must exist behind the head, neck and body edges so the head / body can move
    "hair_back": {"layer": "hair_back", "s": 1,
                  "target": "(C(M('hair_back') | M('hair_front') | M('hair_side_r') | M('hair_side_l') | M('face') | M('neck'), 45) "
                            "| H(M('hair_front') | M('face') | M('neck'))) & H(R('hair_all') | M('face'))",
                  "prompt": "long straight hair, anime style, hair strands, same color, back hair",
                  "neg": "face, eyes, skin, body, clothes, text"},
    "body_under_ribbon": {"layer": "body_top", "target": "M('ribbon_chest') & H(R('body_top'))",
                          "prompt": "anime girl dress bodice fabric, same color, clean", "neg": "ribbon, bow, jewel, text"},
    "skirt_under_ribbon": {"layer": "skirt", "target": "(M('ribbon_waist') | M('skirt_drape')) & H(E(M('skirt'), 4) | M('skirt_frill'))",
                           "prompt": "anime skirt fabric with ruffles, same color", "neg": "ribbon, bow, jewel, text"},
    "legs_under_skirt": {"layer": "leg_r", "target": "UP(M('leg_r'), 0.12) & (M('skirt') | M('skirt_frill') | M('skirt_drape') | M('ribbon_waist'))",
                         "prompt": "anime girl thigh, smooth skin, stocking", "neg": "skirt, fabric, ribbon, text"},
    "arm_under_sleeve": {"layer": "arm_r", "target": "D(M('arm_r'), 40) & M('sleeve_r') & UP(M('sleeve_r'), 0) & ~E(M('sleeve_r'), 60)",
                         "prompt": "anime girl upper arm, smooth skin", "neg": "sleeve, fabric, text"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--jobs", default=",".join(JOBS))
    ap.add_argument("--methods", default="pushpull,telea,lama_big,sd15")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cd = char_dir(a.character)
    rgba = load_rgba(find_original(a.character))
    H, W = rgba.shape[:2]
    s = json.loads((cd / "SOURCE.json").read_text(encoding="utf-8"))["scale"] if (cd / "SOURCE.json").exists() else 1

    def M(pid):
        return np.array(Image.open(cd / "masks" / f"{pid}.refined-mask.png")) > 0

    def R(pid):
        return np.array(Image.open(cd / "masks" / f"{pid}.mask.png")) > 0

    def k(r):
        r = max(1, int(r * s))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def UP(m, frac):
        ys = np.nonzero(m)[0]
        if not len(ys):
            return m
        top, h = ys.min(), np.ptp(ys)
        out = m.copy()
        if frac > 0:
            cols = m[top:top + max(1, h // 20)].any(axis=0)
            out[max(0, top - int(h * frac)):top, :] |= cols[None, :]
        return out
    ns = {"M": M, "R": R, "H": hull, "np": np, "UP": UP,
          "D": lambda m, r: cv2.dilate(m.astype(np.uint8), k(r)) > 0,
          "E": lambda m, r: cv2.erode(m.astype(np.uint8), k(r)) > 0,
          "C": lambda m, r: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k(r)) > 0}
    inpainters = {}
    for job in a.jobs.split(","):
        spec = JOBS[job]
        layer = spec["layer"]
        lay_mask = M(layer)
        target = eval(spec["target"], {"__builtins__": {}}, ns) | lay_mask
        known = lay_mask & (rgba[..., 3] >= 200)
        known = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gen_region = target & ~lay_mask
        if not gen_region.any():
            print(job, "nothing to generate")
            continue
        ty, tx = np.nonzero(target)
        pad = int(0.08 * max(np.ptp(tx), np.ptp(ty))) + 16
        y0, y1, x0, x1 = max(0, ty.min() - pad), min(H, ty.max() + pad), max(0, tx.min() - pad), min(W, tx.max() + pad)
        crop = rgba[y0:y1, x0:x1, :3].copy()
        hole = ~known[y0:y1, x0:x1]
        part = np.zeros_like(rgba)
        part[lay_mask] = rgba[lay_mask]
        results = []
        for meth in a.methods.split(","):
            t = time.perf_counter()
            extra = {}
            if meth == "pushpull":
                fill = fill_pushpull(crop, hole, known=~hole)
            elif meth == "telea":
                fill = fill_telea(crop, hole, 9)
            elif meth.startswith("lama"):
                f = {"lama_anime": "anime-manga-big-lama.pt", "lama_big": "big-lama.pt"}[meth]
                if meth not in inpainters:
                    inpainters[meth] = SpandrelInpainter(models_dir() / "inpaint" / f, a.device).load()
                fill = inpainters[meth](crop, hole, pad=0, max_side=1024)
                extra = {"model_file": f, "infer_s": round(inpainters[meth].timings["infer_s"], 3)}
            elif meth == "sd15":
                from app.image_processing.sd_inpaint import sd_inpaint
                fill, extra = sd_inpaint(crop, hole, prompt=spec["prompt"], negative=spec["neg"], device=a.device,
                                         side=768 if max(crop.shape[:2]) > 900 else 512)
            dt = time.perf_counter() - t
            full = rgba[..., :3].copy()
            full[y0:y1, x0:x1] = fill
            merged, gen = merge_restored(part, full, target)
            od = cd / "restoration" / job / meth
            od.mkdir(parents=True, exist_ok=True)
            Image.fromarray(target.astype(np.uint8) * 255).save(od / "target.mask.png")
            Image.fromarray(gen.astype(np.uint8) * 255).save(od / "generated.mask.png")
            Image.fromarray(merged).save(od / f"{layer}.restored.part.png")
            meta = {"job": job, "layer": layer, "method": meth, "generated": True, "review_status": "unreviewed",
                    "note": "Generated pixels are NEW content, not the hidden original. Target region is a heuristic estimate.",
                    "target_expr": spec["target"], "process_s": round(dt, 3), "crop": [int(x0), int(y0), int(x1), int(y1)],
                    "pixels": {"layer_original": int(lay_mask.sum()), "target": int(target.sum()), "generated": int(gen.sum())},
                    "original_pixels_unchanged": bool(np.array_equal(merged[lay_mask], rgba[lay_mask])), **extra,
                    "files": {"target": rel(od / "target.mask.png"), "generated": rel(od / "generated.mask.png"),
                              "restored_part": rel(od / f"{layer}.restored.part.png")}}
            (od / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            results.append((meth, merged, gen, meta))
            print(job, meth, json.dumps({k2: meta[k2] for k2 in ("process_s", "pixels", "original_pixels_unchanged")}))
        # sheet: original layer | per method (generated area tinted outline) ; checker bg
        h, w = y1 - y0, x1 - x0
        T = 420
        sc = T / max(h, w)
        tw, th = int(w * sc), int(h * sc)
        yy, xx = np.mgrid[:h, :w]
        chk = np.where(((xx // (8 * s)) + (yy // (8 * s))) % 2, 205, 165).astype(np.float32)[..., None]

        def on(img, gen=None):
            al = img[y0:y1, x0:x1, 3:4].astype(np.float32) / 255
            c = img[y0:y1, x0:x1, :3] * al + chk * (1 - al)
            out = Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((tw, th), Image.LANCZOS)
            if gen is not None:
                g = Image.fromarray((gen[y0:y1, x0:x1].astype(np.uint8) * 255)).resize((tw, th), Image.NEAREST)
                edge = np.array(g.filter(__import__("PIL.ImageFilter", fromlist=["x"]).FIND_EDGES)) > 0
                o = np.array(out)
                o[edge] = (255, 0, 255)
                out = Image.fromarray(o)
            return out
        n = len(results) + 2
        sheet = Image.new("RGB", (n * (tw + 6), 2 * (th + 18)), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        sheet.paste(on(part), (0, 18))
        d.text((2, 2), f"{job}: original layer", fill=(255, 255, 0))
        flat = rgba.copy()
        sheet.paste(on(flat), (tw + 6, 18))
        d.text((tw + 8, 2), "original image (context)", fill=(255, 255, 0))
        for i, (meth, merged, gen, meta) in enumerate(results, 2):
            sheet.paste(on(merged), (i * (tw + 6), 18))
            sheet.paste(on(merged, gen), (i * (tw + 6), th + 36))
            d.text((i * (tw + 6) + 2, 2), f"{meth} ({meta['process_s']}s)", fill=(255, 255, 0))
            d.text((i * (tw + 6) + 2, th + 20), "magenta = generated boundary", fill=(255, 0, 255))
        sheet.save(cd / "previews" / f"restore_{job}.png")
    for v in inpainters.values():
        v.unload()


if __name__ == "__main__":
    main()
