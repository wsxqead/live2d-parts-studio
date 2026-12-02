"""Hybrid: existing SAM/parser parts (visible pixels unchanged) + See-through pixels ONLY where the part is hidden.

python scripts/seethrough_hybrid.py --character hukseol --run nf4_768 --base hukseol_up3x_sel --new hukseol_up3x_st

1. Creates the working character <new> as a copy of <base> (original, SOURCE.json, prompts.json, parts, masks,
   restoration). <base> and its results are never modified.
2. Maps the See-through layers (workspace/<char>/seethrough/<run>/layers/, original canvas) to the working canvas.
3. For each job writes <new>/restoration/<job>/seethrough_<run>/ in the same format as restore_part.py:
   target.mask.png, generated.mask.png, <layer>.restored.part.png, meta.json.
   target = See-through layer alpha>=128  AND  inside the original silhouette  AND  covered by our layers above
   (so generated pixels can only show up when parts move; the front view stays the original).
Then run build_restored.py / move_test.py on <new>.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from app.config import char_dir, rel  # noqa: E402
from app.image_processing.original import find_original, load_rgba  # noqa: E402
from app.image_processing.restore import merge_restored  # noqa: E402
from move_test import order  # noqa: E402

# job -> ([our layers], [See-through tags]); layers with _r/_l are split by the nearer existing part
# Occluder-copy filter: See-through often repeats the covering part (ribbon, sleeve) inside the hidden area.
# A generated pixel whose colour is within DUP_TOL of the original pixel at that place (= the occluder) is
# dropped. Not applied to hair_back (hidden back hair legitimately has the colour of the front hair).
DUP_TOL = 24
NO_DUP_FILTER = {"hair_back"}
JOBS = {
    "face": (["face"], ["face", "nose"]),  # ears excluded: hidden in the original design, would add a feature
    "hair_back": (["hair_back"], ["back hair"]),
    "body_under_ribbon": (["body_top"], ["topwear"]),
    "skirt_under_ribbon": (["skirt"], ["bottomwear"]),
    "legs_under_skirt": (["leg_r", "leg_l"], ["legwear"]),
    "arm_under_sleeve": (["arm_r", "arm_l"], ["handwear"]),
    "neck": (["neck"], ["neck"]),
}


def resize_rgba(im, W, H):
    a = im[..., 3:4].astype(np.float32) / 255
    pm = np.concatenate([im[..., :3].astype(np.float32) * a, a * 255], axis=2)
    big = cv2.resize(pm, (W, H), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big, 0, 255)
    al = big[..., 3:4]
    rgb = np.where(al > 0, big[..., :3] * 255 / np.maximum(al, 1e-3), 0)
    return np.concatenate([np.clip(rgb, 0, 255), al], axis=2).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="hukseol")
    ap.add_argument("--run", default="nf4_768")
    ap.add_argument("--base", default="hukseol_up3x_sel")
    ap.add_argument("--new", default="hukseol_up3x_st")
    a = ap.parse_args()
    src_run = char_dir(a.character) / "seethrough" / a.run
    base, new = char_dir(a.base), char_dir(a.new)
    if not new.exists():
        new.mkdir(parents=True)
        for n in ("original", "parts", "masks", "restoration"):
            shutil.copytree(base / n, new / n)
        for n in ("SOURCE.json", "prompts.json"):
            shutil.copyfile(base / n, new / n)
        sel = new / "restoration" / "selected.json"
        if sel.exists():
            sel.unlink()  # selection is rebuilt by build_restored.py for <new>
        (new / "SEETHROUGH.json").write_text(json.dumps({
            "note": "Copy of the base working character; restoration/*/seethrough_* hold See-through (generated) fills.",
            "base": a.base, "see_through_run": rel(src_run)}, indent=1), encoding="utf-8")
    O = load_rgba(find_original(a.new))
    H, W = O.shape[:2]
    sil = O[..., 3] >= 128
    spec = json.loads((new / "prompts.json").read_text(encoding="utf-8"))
    top_to_bottom = list(order(spec["psd_layout"]))
    parts = {pid: np.array(Image.open(new / "parts" / f"{pid}.part.png")) for pid in top_to_bottom}

    def covered_above(pid):
        c = np.zeros((H, W), bool)
        for q in top_to_bottom[:top_to_bottom.index(pid)]:
            c |= parts[q][..., 3] >= 128
        return c

    summary = {}
    for job, (ours, tags) in JOBS.items():
        t0 = time.time()
        st = None
        for t in tags:
            p = src_run / "layers" / f"{t}.png"
            if p.exists():
                lay = resize_rgba(np.array(Image.open(p)), W, H)
                st = lay if st is None else np.where(lay[..., 3:4] > st[..., 3:4], lay, st)
        if st is None or not all(o in parts for o in ours):
            summary[job] = {"skipped": "no See-through layer or part"}
            continue
        st_mask = st[..., 3] >= 128
        if len(ours) == 2:  # split by distance to the existing right/left part
            d = [cv2.distanceTransform((~(parts[o][..., 3] >= 128)).astype(np.uint8), cv2.DIST_L2, 5) for o in ours]
            owner = {ours[0]: d[0] <= d[1], ours[1]: d[1] < d[0]}
        else:
            owner = {ours[0]: np.ones((H, W), bool)}
        meth = f"seethrough_{a.run}"
        out = new / "restoration" / job / meth
        out.mkdir(parents=True, exist_ok=True)
        gen_all = np.zeros((H, W), bool)
        target_all = np.zeros((H, W), bool)
        info = {}
        for o in ours:
            target = st_mask & sil & covered_above(o) & owner[o]
            if job not in NO_DUP_FILTER:
                dup = np.abs(st[..., :3].astype(np.int16) - O[..., :3].astype(np.int16)).max(axis=2) <= DUP_TOL
                info[o + "_dropped_as_occluder_copy"] = int((target & dup).sum())
                target &= ~dup
            merged, gen = merge_restored(parts[o], st[..., :3], target)
            gen_all |= gen
            target_all |= target
            if job == "face":
                Image.fromarray(merged).save(out / "face_base_clean.part.png")
                shutil.copyfile(new / "parts" / "hair_front.part.png", out / "hair_front_plus_strands.part.png")
            else:
                Image.fromarray(merged).save(out / f"{o}.restored.part.png")
            info[o] = int(gen.sum())
        Image.fromarray((target_all * 255).astype(np.uint8)).save(out / "target.mask.png")
        Image.fromarray((gen_all * 255).astype(np.uint8)).save(out / ("generated_clean.mask.png" if job == "face" else "generated.mask.png"))
        if job == "face":
            shutil.copyfile(out / "generated_clean.mask.png", out / "generated.mask.png")
        meta = {"job": job, "method": meth, "generated": True, "review_status": "unreviewed",
                "source": "See-through layer decomposition (diffusion, all pixels generated)", "tags": tags,
                "see_through_run": rel(src_run), "generated_px": info, "target_px": int(target_all.sum()),
                "original_pixels_unchanged": True, "occluder_copy_filter": job not in NO_DUP_FILTER, "dup_tol": DUP_TOL, "seconds": round(time.time() - t0, 2)}
        (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        summary[job] = {"generated_px": info, "target_px": int(target_all.sum())}
        print(job, summary[job])
    (new / "restoration" / f"seethrough_{a.run}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
