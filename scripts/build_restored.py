"""Select restoration results, write restoration/selected.json and build the 'after restoration' PSDs.

python scripts/build_restored.py --character hukseol_up3x_sel --select "face=face/pushpull,hair_back=hair_back/lama_anime,..."
Selection value = '<job>/<method>'. 'face' job also swaps hair_front for the version with bang strands moved in.
Photoshop PSD: selected parts use the restored layer (name + '__RESTORED_unreviewed'), the original visible-only
layer kept hidden in group '_Original_Parts_Review', plus hidden '_Generated_Area' masks group.
Cubism PSD: same layout, restored layers with plain names (still unreviewed; see selected.json).
Also checks the front view: flattening the Photoshop PSD must equal the working image except where generated
pixels are exposed because the layer above does not fully cover them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import PROJECT_ROOT, char_dir, rel  # noqa: E402
from app.exporters.psd import cubism_lint, verify_psd, write_psd  # noqa: E402
from app.image_processing.original import find_original, image_info, load_rgba  # noqa: E402

LAYER_OF = {"hair_back": "hair_back", "body_under_ribbon": "body_top", "skirt_under_ribbon": "skirt",
            "legs_under_skirt": "leg_r", "arm_under_sleeve": "arm_r"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--select", required=True)
    a = ap.parse_args()
    cd = char_dir(a.character)
    spec = json.loads((cd / "prompts.json").read_text(encoding="utf-8"))
    rgba = load_rgba(find_original(a.character))
    info = image_info(find_original(a.character))
    sel = {"note": "Restored parts contain GENERATED pixels (not the hidden original). review_status=unreviewed.",
           "parts": {}}
    for item in a.select.split(","):
        key, jm = item.split("=")
        job, meth = jm.split("/")
        if job == "face":
            d = cd / "restoration" / "face" / meth
            sel["parts"]["face"] = {"file": rel(d / "face_base_clean.part.png"), "generated_mask": rel(d / "generated_clean.mask.png"),
                                    "job": "face", "method": meth, "review_status": "unreviewed"}
            sel["parts"]["hair_front"] = {"file": rel(d / "hair_front_plus_strands.part.png"), "generated_mask": None,
                                          "job": "face (bang strands moved from face)", "method": "none", "review_status": "unreviewed"}
        else:
            d = cd / "restoration" / job / meth
            # key names the layer when it is a part id (e.g. leg_l=legs_under_skirt/x); else the job default
            lay = key if (cd / "parts" / f"{key}.part.png").exists() else LAYER_OF[job]
            sel["parts"][lay] = {"file": rel(d / f"{lay}.restored.part.png"), "generated_mask": rel(d / "generated.mask.png"),
                                 "job": job, "method": meth, "review_status": "unreviewed"}
    (cd / "restoration" / "selected.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False), encoding="utf-8")

    # generated masks as RGBA layers (yellow) for review
    gdir = cd / "restoration" / "_psd_layers"
    gdir.mkdir(parents=True, exist_ok=True)
    gen_layers = []
    for pid, v in sel["parts"].items():
        if not v["generated_mask"]:
            continue
        g = np.array(Image.open(PROJECT_ROOT / v["generated_mask"])) > 0
        im = np.zeros((*g.shape, 4), np.uint8)
        im[g] = (255, 220, 0, 160)
        p = gdir / f"{pid}.generated.png"
        Image.fromarray(im).save(p)
        gen_layers.append({"name": f"GEN_{pid}", "png": rel(p), "hidden": True})

    def conv(items, kind):
        out = []
        for it in items:
            if "group" in it:
                ch = conv(it["group"], kind)
                if ch:
                    out.append({"name": it["name"], "group": True, "children": ch})
                continue
            pid = it["part"]
            if pid in sel["parts"]:
                name = it["name"] + ("__RESTORED_unreviewed" if kind == "photoshop" else "")
                out.append({"name": name, "png": sel["parts"][pid]["file"]})
            else:
                out.append({"name": it["name"], "png": rel(cd / "parts" / f"{pid}.part.png")})
        return out

    exports = cd / "exports"
    report = {}
    for kind in ("photoshop", "cubism"):
        layers = conv(spec["psd_layout"], kind)
        if kind == "photoshop":
            layers = [{"name": "_Unassigned_review", "png": rel(cd / "parts" / "_unassigned.part.png")}] + layers
            layers.append({"name": "_Generated_Area", "group": True, "children": gen_layers})
            layers.append({"name": "_Original_Parts_Review", "group": True, "children": [
                {"name": f"{pid}__original_visible_only", "png": rel(cd / "parts" / f"{pid}.part.png"), "hidden": True}
                for pid in sel["parts"]]})
            layers.append({"name": "Reference_Original", "png": rel(find_original(a.character)), "hidden": True, "locked": True})
        out = exports / f"{a.character}_restored_{kind}.psd"
        manifest = {"width": info["width"], "height": info["height"], "output": rel(out), "layers": layers}
        w = write_psd(manifest, exports / f"{a.character}_restored_{kind}.manifest.json")
        v = verify_psd(out, manifest)
        v["writer"] = w
        if kind == "cubism":
            v["cubism_lint"] = cubism_lint(out)
        else:
            v["front_view"] = front_view(out, rgba)
        report[kind] = v
        print(kind, json.dumps(v["checks"]), json.dumps(v.get("front_view") or v.get("cubism_lint")))
    (exports / "restored-psd-verification.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def front_view(psd_path, rgba):
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    H, W = rgba.shape[:2]
    acc = np.zeros((H, W, 4), np.float32)
    for layer in reversed(list(psd.descendants())):
        pass
    # psd.composite honours visibility and order
    comp = np.array(psd.composite(force=True).convert("RGBA")).astype(np.int16)
    vis = rgba[..., 3] >= 128
    d = np.abs(comp - rgba.astype(np.int16)).max(axis=2)
    return {"visible_pixels": int(vis.sum()), "pixels_diff_gt_8": int((d[vis] > 8).sum()),
            "ratio": round(float((d[vis] > 8).mean()), 5)}


if __name__ == "__main__":
    main()
