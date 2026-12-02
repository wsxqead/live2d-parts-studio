"""Pixel-preserving part extraction + file output (Phase 2)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import char_dir, rel

# Validation status vocabulary (written into metadata, never upgraded automatically)
STATUS = ("unreviewed", "ok", "partial", "failed")


def compose_alpha(orig_alpha: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """part alpha = original alpha x mask. Binary mask -> exact copy of original
    alpha inside, 0 outside. Soft mask (uint8) -> round(a * m / 255)."""
    if mask.dtype == bool:
        return np.where(mask, orig_alpha, 0).astype(np.uint8)
    m = mask.astype(np.uint16)
    return ((orig_alpha.astype(np.uint16) * m + 127) // 255).astype(np.uint8)


def extract_part(original_rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Full-canvas RGBA part. RGB copied verbatim where the part alpha > 0;
    RGB zeroed where alpha == 0 (fully transparent, so no visible change)."""
    assert mask.shape == original_rgba.shape[:2], "mask/original size mismatch"
    a = compose_alpha(original_rgba[..., 3], mask)
    out = np.zeros_like(original_rgba)
    vis = a > 0
    out[vis, :3] = original_rgba[vis, :3]
    out[..., 3] = a
    return out


def bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]  # x0,y0,x1,y1 (exclusive)


def preview(original_rgba: np.ndarray, mask: np.ndarray, color=(255, 0, 80), opacity=0.5) -> np.ndarray:
    """Original flattened on grey, mask tinted + outlined. RGB uint8."""
    import cv2
    rgb = original_rgba[..., :3].astype(np.float32)
    a = original_rgba[..., 3:4].astype(np.float32) / 255
    base = rgb * a + 200 * (1 - a)
    m = mask.astype(bool)
    base[m] = base[m] * (1 - opacity) + np.array(color, np.float32) * opacity
    out = np.clip(base, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), max(1, original_rgba.shape[0] // 1500))
    return out


def save_png(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else {3: "RGB", 4: "RGBA"}[arr.shape[2]]
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    Image.fromarray(arr, mode).save(path, optimize=False, compress_level=6)


def write_part(*, character: str, part_id: str, part_name: str, original_rgba: np.ndarray,
               original_info: dict, raw_mask: np.ndarray, model: dict, prompt: dict,
               refinements: list | None = None, timings: dict | None = None,
               status: str = "unreviewed", occluded: bool = True, notes: str = "",
               out_dir: Path | None = None, save_cropped: bool = False,
               refined_mask: np.ndarray | None = None, extra: dict | None = None) -> dict:
    """Write mask / refined-mask / part / preview / json for one part.
    `refined_mask` (bool/uint8) bypasses `refinements` ops; describe it in `refinements`."""
    from app.image_processing.masks import apply_refinements
    assert status in STATUS
    t0 = time.perf_counter()
    out_dir = out_dir or char_dir(character) / "parts"
    mask_dir = char_dir(character) / "masks"
    prev_dir = char_dir(character) / "previews"

    files = {}
    save_png(raw_mask.astype(bool), mask_dir / f"{part_id}.mask.png")
    files["mask"] = rel(mask_dir / f"{part_id}.mask.png")
    final = raw_mask.astype(bool)
    if refined_mask is not None:
        final = refined_mask
        save_png(final, mask_dir / f"{part_id}.refined-mask.png")
        files["refined_mask"] = rel(mask_dir / f"{part_id}.refined-mask.png")
    elif refinements:
        binm, soft = apply_refinements(raw_mask, refinements)
        final = soft if soft is not None else binm
        save_png(final, mask_dir / f"{part_id}.refined-mask.png")
        files["refined_mask"] = rel(mask_dir / f"{part_id}.refined-mask.png")

    part = extract_part(original_rgba, final)
    save_png(part, out_dir / f"{part_id}.part.png")
    files["part"] = rel(out_dir / f"{part_id}.part.png")
    vis = part[..., 3] > 0
    bb = bbox(vis)
    if save_cropped and bb:
        x0, y0, x1, y1 = bb
        save_png(part[y0:y1, x0:x1], out_dir / f"{part_id}.crop.png")
        files["cropped_part"] = rel(out_dir / f"{part_id}.crop.png")
    save_png(preview(original_rgba, final if final.dtype == bool else final > 0), prev_dir / f"{part_id}.preview.png")
    files["preview"] = rel(prev_dir / f"{part_id}.preview.png")

    H, W = original_rgba.shape[:2]
    meta = {
        "part_id": part_id, "part_name": part_name, "character_id": character,
        "original": original_info, "canvas": {"width": W, "height": H},
        "bbox": None if bb is None else {"x": bb[0], "y": bb[1], "width": bb[2] - bb[0], "height": bb[3] - bb[1]},
        "visible_pixels": int(vis.sum()),
        "model": model, "prompt": prompt,
        "refinements": refinements or [],
        "timings": {**(timings or {}), "export_s": round(time.perf_counter() - t0, 3)},
        "validation_status": status,
        "needs_manual_restoration": occluded,
        "notes": notes,
        **(extra or {}),
        "files": files,
        "coordinate_system": "original image pixels, origin top-left, L/R = character's own left/right",
    }
    (out_dir / f"{part_id}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
