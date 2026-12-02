"""Common segmentation interface shared by every model backend.

All coordinates are ORIGINAL-image pixel coordinates (x, y), float allowed.
All returned masks are bool arrays at ORIGINAL resolution (H, W).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Prompt:
    positive: list = field(default_factory=list)   # [[x, y], ...]
    negative: list = field(default_factory=list)   # [[x, y], ...]
    box: Optional[list] = None                     # [x0, y0, x1, y1]

    def arrays(self, offset=(0, 0), scale=1.0):
        pts = [*self.positive, *self.negative]
        labels = [1] * len(self.positive) + [0] * len(self.negative)
        pc = (np.array(pts, dtype=np.float32) - np.array(offset, np.float32)) * scale if pts else None
        pl = np.array(labels, dtype=np.int32) if pts else None
        bx = None
        if self.box is not None:
            b = np.array(self.box, dtype=np.float32)
            b = (b - np.array([*offset, *offset], np.float32)) * scale
            bx = b
        return pc, pl, bx

    def to_dict(self):
        return {"positive": self.positive, "negative": self.negative, "box": self.box}

    @staticmethod
    def from_dict(d):
        return Prompt(d.get("positive", []) or [], d.get("negative", []) or [], d.get("box"))


@dataclass
class Candidate:
    mask: np.ndarray       # bool, (H, W) original resolution
    score: float
    logits: Optional[np.ndarray] = None  # low-res logits, reusable for refinement


@dataclass
class SegResult:
    candidates: list
    timings: dict


class Segmenter:
    """Subclasses implement _load, _embed(rgb), _predict(pc, pl, box, multimask, prev_logits)."""
    name = "base"
    version = ""
    license = ""

    def __init__(self, device: str = "auto"):
        from app.utils.device import resolve_device
        self.device = resolve_device(device)
        self.loaded = False
        self.timings: dict = {}
        self._image_key = None
        self._image_shape = None
        self._crop = None  # (x0, y0, x1, y1) of the current embedded region

    # ---- lifecycle ---------------------------------------------------
    def load(self):
        t = time.perf_counter()
        self._load()
        self._sync()
        self.timings["load_s"] = time.perf_counter() - t
        self.loaded = True
        return self

    def unload(self):
        for k in list(self.__dict__):
            if k.startswith("_m"):
                setattr(self, k, None)
        self.loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _sync(self):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    # ---- image embedding (cached per image + crop) ---------------------
    def set_image(self, rgb: np.ndarray, key: str, crop=None) -> float:
        """Embed `rgb` (H,W,3 uint8). `crop` limits embedding to a region (higher
        effective resolution for small parts). Returns seconds spent (0 if cached)."""
        H, W = rgb.shape[:2]
        crop = tuple(int(v) for v in crop) if crop else (0, 0, W, H)
        cache_key = (key, crop)
        if cache_key == self._image_key:
            return 0.0
        x0, y0, x1, y1 = crop
        t = time.perf_counter()
        self._embed(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
        self._sync()
        dt = time.perf_counter() - t
        self._image_key, self._image_shape, self._crop = cache_key, (H, W), crop
        return dt

    def predict(self, prompt: Prompt, multimask: bool = True, prev_logits=None) -> list:
        x0, y0, x1, y1 = self._crop
        pc, pl, bx = prompt.arrays(offset=(x0, y0))
        masks, scores, logits = self._predict(pc, pl, bx, multimask, prev_logits)
        self._sync()
        H, W = self._image_shape
        out = []
        for i in np.argsort(-np.asarray(scores)):
            full = np.zeros((H, W), dtype=bool)
            full[y0:y1, x0:x1] = masks[i].astype(bool)
            out.append(Candidate(full, float(scores[i]), None if logits is None else logits[i:i + 1]))
        return out

    # ---- to implement ------------------------------------------------
    def _load(self):
        raise NotImplementedError

    def _embed(self, rgb):
        raise NotImplementedError

    def _predict(self, pc, pl, box, multimask, prev_logits):
        raise NotImplementedError


def crop_for_box(box, shape, margin=0.25, min_size=512):
    """Square-ish crop around a box with margin, clipped to image bounds.
    min_size 512: smaller crops get upscaled >2x to the 1024 SAM input and produce
    dotted/speckled masks (measured on hukseol hair_side_r: 502 speckle px at 256 vs 0 at 512)."""
    H, W = shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    mx, my = max(w * margin, (min_size - w) / 2, 0), max(h * margin, (min_size - h) / 2, 0)
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(W, int(np.ceil(x1 + mx))), min(H, int(np.ceil(y1 + my))))
