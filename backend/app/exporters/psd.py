"""Phase 3: build PSD via Node ag-psd, then independently re-read with psd-tools."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import PROJECT_ROOT, rel

WRITER = PROJECT_ROOT / "tools" / "psd-export" / "write-psd.mjs"


def layout_from_parts(character: str, layout: list, parts_dir: Path, include_reference: bool,
                      original_path: Path | None) -> tuple[list, list]:
    """layout: TOP->BOTTOM list of {"name", "part": part_id} or {"name", "group": [...]}.
    Missing parts are skipped and reported."""
    missing = []

    def conv(items):
        out = []
        for it in items:
            if "group" in it:
                ch = conv(it["group"])
                if ch:
                    out.append({"name": it["name"], "group": True, "children": ch})
                continue
            png = parts_dir / f"{it['part']}.part.png"
            if png.exists():
                out.append({"name": it["name"], "png": rel(png)})
            else:
                missing.append(it["part"])
        return out

    layers = conv(layout)
    if include_reference and original_path is not None:
        layers.append({"name": "Reference_Original", "png": rel(original_path), "hidden": True, "locked": True})
    return layers, missing


def write_psd(manifest: dict, manifest_path: Path) -> dict:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node not found in PATH")
    manifest = {**manifest, "baseDir": Path(*[".."] * len(manifest_path.parent.relative_to(PROJECT_ROOT).parts)).as_posix() or "."}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([node, str(WRITER), str(manifest_path)], capture_output=True, text=True,
                       cwd=WRITER.parent, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def _flatten(layers, prefix=""):
    for n in layers:
        if n.get("group"):
            yield from _flatten(n["children"], prefix + n["name"] + "/")
        else:
            yield prefix + n["name"], n


def cubism_lint(psd_path: Path) -> dict:
    """Static checks for Live2D Cubism import (NOT a substitute for opening it in Cubism)."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    pixel = [l for l in psd.descendants() if not l.is_group()]
    names = [l.name for l in pixel]
    issues = {
        "duplicate_names": sorted({n for n in names if names.count(n) > 1}),
        "non_ascii_names": [n for n in names if not n.isascii()],
        "empty_layers": [l.name for l in pixel if l.bbox[2] <= l.bbox[0]],
        "hidden_layers": [l.name for l in pixel if not l.visible],
        "non_normal_blend": [l.name for l in pixel if str(l.blend_mode).split(".")[-1].upper() != "NORMAL"],
        "opacity_not_100": [l.name for l in pixel if l.opacity != 255],
        "clipping_layers": [l.name for l in pixel if l.clipping_layer],
        "with_effects": [l.name for l in pixel if l.has_effects()],
        "reference_layer_present": "Reference_Original" in names,
        "unassigned_layer_present": any(n.startswith("_Unassigned") for n in names),
    }
    issues["pass"] = not any(v for k, v in issues.items() if k != "pass")
    issues["layer_count"] = len(pixel)
    return issues


def verify_psd(psd_path: Path, manifest: dict) -> dict:
    """Re-read with psd-tools (independent of the writer) and compare."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    checks = {}
    checks["canvas"] = (psd.width, psd.height) == (manifest["width"], manifest["height"])
    from psd_tools.constants import ColorMode
    checks["color_mode_rgb"] = psd.color_mode == ColorMode.RGB
    checks["depth_8bit"] = psd.depth == 8

    read = []

    def walk(group, prefix=""):
        # psd-tools iterates bottom -> top; collect top -> bottom
        for layer in reversed(list(group)):
            if layer.is_group():
                read.append((prefix + layer.name, "group", layer))
                walk(layer, prefix + layer.name + "/")
            else:
                read.append((prefix + layer.name, "pixel", layer))

    walk(psd)
    expected = list(_flatten(manifest["layers"]))
    got_pixels = [(n, l) for n, k, l in read if k == "pixel"]
    checks["layer_count"] = len(got_pixels) == len(expected)
    checks["layer_names_and_order"] = [n for n, _ in got_pixels] == [n for n, _ in expected]
    checks["groups"] = [n for n, k, _ in read if k == "group"]

    per_layer = []
    all_px, all_pos = True, True
    base = PROJECT_ROOT
    for (name, layer), (_, spec) in zip(got_pixels, expected):
        src = np.array(Image.open(base / spec["png"]).convert("RGBA"))
        ys, xs = np.nonzero(src[..., 3])
        exp_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)
        pos_ok = tuple(layer.bbox) == exp_box
        px_ok = True
        if len(xs):
            arr = layer.numpy(channel=None)  # float 0..1, (h, w, 4)
            arr = np.rint(arr * 255).astype(np.uint8)
            x0, y0, x1, y1 = exp_box
            crop = src[y0:y1, x0:x1]
            vis = crop[..., 3] > 0
            px_ok = arr.shape == crop.shape and np.array_equal(arr[vis], crop[vis]) and \
                np.array_equal(arr[..., 3], crop[..., 3])
        all_px &= px_ok
        all_pos &= pos_ok
        per_layer.append({"name": name, "bbox": list(layer.bbox), "visible": layer.visible,
                          "position_ok": pos_ok, "pixels_ok": px_ok})
    checks["positions_match"] = all_pos
    checks["pixels_and_alpha_match"] = all_px
    checks["reference_hidden"] = all(not l["visible"] for l in per_layer if l["name"].endswith("Reference_Original")) \
        if any(l["name"].endswith("Reference_Original") for l in per_layer) else None
    return {"psd": rel(psd_path), "bytes": psd_path.stat().st_size, "checks": checks, "layers": per_layer}
