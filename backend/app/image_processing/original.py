"""Read-only access to original illustrations."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import char_dir, rel


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_original(character: str) -> Path:
    files = sorted(p for p in (char_dir(character) / "original").iterdir() if p.suffix.lower() == ".png")
    if not files:
        raise FileNotFoundError(f"No PNG in workspace/{character}/original")
    return files[0]


def image_info(path: Path) -> dict:
    with Image.open(path) as im:
        mode, size = im.mode, im.size
        has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info)
        bits = {"I;16": 16, "I": 32, "F": 32}.get(mode, 8)
        icc = bool(im.info.get("icc_profile"))
        dpi = im.info.get("dpi")
    return {"file": path.name, "path": rel(path), "width": size[0], "height": size[1], "mode": mode,
            "has_alpha": has_alpha, "bits_per_channel": bits, "icc_profile": icc,
            "dpi": [float(d) for d in dpi] if dpi else None,
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def load_rgba(path: Path) -> np.ndarray:
    """Original as (H, W, 4) uint8. Images without alpha get alpha=255.
    Palette / LA / RGB are expanded losslessly; 16-bit inputs are rejected
    rather than silently quantised."""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I", "F", "RGBA;16", "RGB;16"):
            raise ValueError(f"{im.mode} (>8bit) not supported in PoC; convert explicitly first")
        return np.array(im.convert("RGBA"))
