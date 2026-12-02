"""Phase 2+3: build final part masks from benchmark runs, write parts, build + verify PSDs.

python scripts/export_parts.py --character hukseol [--sam-run sam2.1_small__cuda] [--parser-run seethrough_parser__cuda]

Per part in prompts.json:
  "recipe": python expression over masks (default "S"), names:
      S                 SAM mask of this part from --sam-run
      S2('run', 'alt1') SAM mask of this part from another run / alternative candidate
      P('hair', ...)    union of See-through parser classes (--parser-run)
      M('part_id')      final (raw) mask of another part (resolved recursively)
      B                 this part's box;  CR / CL  = character-right (screen-left) / character-left half
  "grade": A|B|C|D, "status", "occluded", "notes", "issues": [...]
Exclusive assignment for the PSD: the TOPMOST layer in psd_layout keeps a pixel; lower layers lose it.
That is written as the refined mask; the raw recipe mask is kept as *.mask.png.
Visible original pixels claimed by no layer go to "_unassigned" (Photoshop PSD only).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import char_dir, rel  # noqa: E402
from app.exporters.psd import cubism_lint, layout_from_parts, verify_psd, write_psd  # noqa: E402
from app.image_processing.original import find_original, image_info, load_rgba  # noqa: E402
from app.image_processing.parts import write_part  # noqa: E402


def layout_order(layout):
    for it in layout:
        if "group" in it:
            yield from layout_order(it["group"])
        else:
            yield it["part"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--sam-run", default="sam2.1_small__cuda")
    ap.add_argument("--parser-run", default="seethrough_parser__cuda")
    ap.add_argument("--no-psd", action="store_true")
    a = ap.parse_args()
    cd = char_dir(a.character)
    spec = json.loads((cd / "prompts.json").read_text(encoding="utf-8"))
    parts = {p["id"]: p for p in spec["parts"]}
    orig_path = find_original(a.character)
    info = image_info(orig_path)
    rgba = load_rgba(orig_path)
    H, W = rgba.shape[:2]
    visible = rgba[..., 3] > 0
    cx = spec.get("center_x", W / 2)
    xs = np.arange(W)[None, :].repeat(H, 0)
    bench = cd / "benchmarks"

    def load(p):
        return np.array(Image.open(p)) > 0

    raw, used_runs = {}, {}

    def resolve(pid, stack=()):
        if pid in raw:
            return raw[pid]
        if pid in stack:
            raise ValueError(f"recipe cycle: {stack + (pid,)}")
        p = parts[pid]
        runs = set()

        def S2(run, alt=None):
            runs.add(run)
            return load(bench / run / (f"{pid}.{alt}.mask.png" if alt else f"{pid}.mask.png"))

        def P(*classes):
            runs.add(a.parser_run)
            return np.logical_or.reduce([load(bench / a.parser_run / f"cls_{c}.mask.png") for c in classes])

        box = np.zeros((H, W), bool)
        if p.get("box"):
            x0, y0, x1, y1 = (int(v) for v in p["box"])
            box[max(0, y0):y1, max(0, x0):x1] = True
        def U():
            """Raw mask of this part from the SOURCE (original-resolution) character, smooth-upscaled
            (bilinear, threshold 0.5) to this working image. Approach '1b' of Phase 4.1."""
            src = json.loads((cd / "SOURCE.json").read_text(encoding="utf-8"))["source_character"]
            m0 = load(char_dir(src) / "masks" / f"{pid}.mask.png").astype(np.float32)
            runs.add(f"upscaled-mask:{src}")
            return cv2.resize(m0, (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5

        recipe = p.get("recipe", "S")
        ns = {"S2": S2, "P": P, "M": lambda q: resolve(q, stack + (pid,)), "B": box, "U": U,
              "CR": xs < cx, "CL": xs >= cx, "np": np}
        if "S" in recipe.replace("S2", ""):
            ns["S"] = S2(a.sam_run)
        m = eval(recipe, {"__builtins__": {}}, ns)  # recipes are authored in prompts.json, not user input
        raw[pid] = np.asarray(m, bool) & visible
        used_runs[pid] = sorted(runs)
        return raw[pid]

    for pid in parts:
        resolve(pid)

    order = list(layout_order(spec["psd_layout"]))
    taken = np.zeros((H, W), bool)
    exclusive = {}
    for pid in order:
        exclusive[pid] = raw[pid] & ~taken
        taken |= raw[pid]
    unassigned = visible & ~taken

    sam_res = json.loads((bench / a.sam_run / "result.json").read_text(encoding="utf-8"))
    metas = []
    for pid, p in parts.items():
        in_psd = pid in order
        above = order[:order.index(pid)] if in_psd else []
        lost = int((raw[pid] & ~exclusive[pid]).sum()) if in_psd else 0
        meta = write_part(
            character=a.character, part_id=pid, part_name=p["name"], original_rgba=rgba, original_info=info,
            raw_mask=raw[pid], refined_mask=exclusive.get(pid),
            model={"recipe": p.get("recipe", "S"), "runs": used_runs[pid],
                   "sam_run": a.sam_run, "sam_version": sam_res.get("model_version"),
                   "parser_run": a.parser_run, "device": sam_res.get("device_resolved")},
            prompt={"positive": p.get("positive", []), "negative": p.get("negative", []), "box": p.get("box"),
                    "refine": p.get("refine"), "crop": p.get("crop", False)},
            refinements=([{"op": "exclusive_by_layer_order", "layers_above": above, "pixels_removed": lost}]
                         if in_psd else []),
            timings={k: v for k, v in sam_res["parts"].get(pid, {}).items() if k.endswith("_s")},
            status=p.get("status", "unreviewed"), occluded=p.get("occluded", True), notes=p.get("notes", ""),
            extra={"grade": p.get("grade"), "issues": p.get("issues", []), "in_psd": in_psd},
            save_cropped=True)
        metas.append(meta)
        print(f"{pid:14s} raw={int(raw[pid].sum()):7d} final={meta['visible_pixels']:7d} grade={p.get('grade')}")

    meta = write_part(character=a.character, part_id="_unassigned", part_name="_Unassigned (review)",
                      original_rgba=rgba, original_info=info, raw_mask=unassigned,
                      model={"recipe": "visible & ~union(all PSD parts)"}, prompt={},
                      status="unreviewed", occluded=False,
                      notes="Original pixels that no part claimed. Kept so the PSD composite equals the original.")
    cover = {"visible_pixels": int(visible.sum()), "assigned": int((visible & taken).sum()),
             "unassigned": int(unassigned.sum())}
    cover["unassigned_ratio"] = round(cover["unassigned"] / cover["visible_pixels"], 4)
    # alpha-weighted (what you actually see)
    al = rgba[..., 3].astype(np.float64)
    cover["unassigned_alpha_weighted_ratio"] = round(float(al[unassigned].sum() / al[visible].sum()), 4)
    print("coverage", cover)

    if a.no_psd:
        return
    exports = cd / "exports"
    exports.mkdir(exist_ok=True)
    report = {"coverage": cover}
    for kind, with_ref in (("photoshop", True), ("cubism", False)):
        layout = spec["psd_layout"]
        if kind == "photoshop":
            layout = [{"name": "_Unassigned_review", "part": "_unassigned"}] + layout
        layers, missing = layout_from_parts(a.character, layout, cd / "parts", with_ref, orig_path)
        manifest = {"width": info["width"], "height": info["height"],
                    "output": rel(exports / f"{a.character}_{kind}.psd"), "layers": layers}
        w = write_psd(manifest, exports / f"{a.character}_{kind}.manifest.json")
        v = verify_psd(ROOT / manifest["output"], manifest)
        v["missing_parts"] = missing
        v["writer"] = w
        if kind == "photoshop":
            v["checks"]["composite_equals_original"] = composite_check(ROOT / manifest["output"], rgba)
        else:
            v["cubism_lint"] = cubism_lint(ROOT / manifest["output"])
            print("cubism_lint", json.dumps(v["cubism_lint"], ensure_ascii=False))
        report[kind] = v
        print(kind, json.dumps(v["checks"], ensure_ascii=False))
    (exports / "psd-verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def composite_check(psd_path, rgba):
    """Every visible pixel lives in exactly one layer, so flattening all visible layers must give the
    original back: RGB exact where alpha>0, alpha exact everywhere."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    H, W = rgba.shape[:2]
    acc = np.zeros((H, W, 4), np.uint8)
    count = np.zeros((H, W), np.uint8)
    for layer in psd.descendants():
        if layer.is_group() or not layer.visible or layer.name == "Reference_Original":
            continue
        x0, y0, x1, y1 = layer.bbox
        if x1 <= x0:
            continue
        arr = np.rint(layer.numpy(channel=None) * 255).astype(np.uint8)
        on = arr[..., 3] > 0
        sub = acc[y0:y1, x0:x1]
        sub[on] = arr[on]
        count[y0:y1, x0:x1] += on
    vis = rgba[..., 3] > 0
    return {"pixels_in_more_than_one_layer": int((count > 1).sum()),
            "alpha_equal": bool(np.array_equal(acc[..., 3], rgba[..., 3])),
            "rgb_equal_where_visible": bool(np.array_equal(acc[vis][:, :3], rgba[vis][:, :3]))}


if __name__ == "__main__":
    main()
