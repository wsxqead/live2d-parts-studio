"""Phase 5: occluded-region restoration helpers.

Rules (enforced here, tested in tests/test_restore.py):
  * visible original pixels of a part are NEVER changed by restoration;
  * only pixels inside `target` (and outside the part's visible area) receive generated content;
  * every generated pixel is recorded in a separate 'generated' mask so it can be reviewed / discarded.
"""
from __future__ import annotations

import time

import cv2
import numpy as np


# ------------------------------------------------------------------ target shapes
def ellipse_from_contour(mask: np.ndarray, use_below_y: int | None = None) -> np.ndarray:
    """Fit an ellipse to the outer contour of `mask` (optionally only contour points below a y,
    e.g. the jaw line, which is not hidden by hair) and return the filled ellipse."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack(cnts).reshape(-1, 2)
    if use_below_y is not None:
        pts = pts[pts[:, 1] >= use_below_y]
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32))
    out = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(out, ((cx, cy), (w, h), ang), 1, -1)
    return out > 0


def hull(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = cv2.convexHull(np.vstack(cnts))
    out = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(out, [h], 1)
    return out > 0


# ------------------------------------------------------------------ fill methods
def fill_telea(rgb, hole, radius=5):
    return cv2.inpaint(rgb, hole.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)


def fill_ns(rgb, hole, radius=5):
    return cv2.inpaint(rgb, hole.astype(np.uint8) * 255, radius, cv2.INPAINT_NS)


def fill_pushpull(rgb, hole, known=None):
    """Smooth gradient continuation ('skin gradient extension'): pyramid push-pull of the known
    colours into the hole. No texture is invented, only smooth shading."""
    known = (~hole) if known is None else known
    img = rgb.astype(np.float32)
    w = known.astype(np.float32)
    pyr = [(img * w[..., None], w)]
    while min(pyr[-1][1].shape) > 2:
        c, ww = pyr[-1]
        pyr.append((cv2.pyrDown(c), cv2.pyrDown(ww)))
    c, ww = pyr[-1]
    cur = c / np.maximum(ww, 1e-6)[..., None]
    for c, ww in reversed(pyr[:-1]):
        up = cv2.resize(cur, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        known_col = c / np.maximum(ww, 1e-6)[..., None]
        a = np.clip(ww, 0, 1)[..., None]
        cur = known_col * a + up * (1 - a)
    out = rgb.copy()
    out[hole] = np.clip(np.rint(cur[hole]), 0, 255).astype(np.uint8)
    return out


class SpandrelInpainter:
    """LaMa / MAT style inpainting models loaded with spandrel. Works on a crop around the hole."""

    def __init__(self, path, device="auto"):
        from app.utils.device import resolve_device
        self.path, self.device = str(path), resolve_device(device)
        self.timings = {}

    def load(self):
        import torch
        from spandrel import ModelLoader
        from spandrel import UnsupportedModelError
        t = time.perf_counter()
        try:
            d = ModelLoader().load_from_file(self.path)
        except UnsupportedModelError:
            # IOPaint's anime-manga-big-lama.pt is TorchScript whose keys carry an extra 'model.' prefix
            # ('model.generator.model.*'); strip it so spandrel's LaMa detector recognises it.
            sd = torch.jit.load(self.path, map_location="cpu").state_dict()
            sd = {k[len("model."):] if k.startswith("model.generator.") else k: v for k, v in sd.items()}
            d = ModelLoader().load_from_state_dict(sd)
        self.arch = d.architecture.name if hasattr(d.architecture, "name") else str(d.architecture)
        self.model = d.model.eval().to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["load_s"] = time.perf_counter() - t
        return self

    def __call__(self, rgb, hole, pad=64, max_side=1024):
        """Inpaint `hole` in a padded crop (multiple of 8). Large crops are downscaled to max_side
        for the model and the result upscaled back only inside the hole."""
        import torch
        ys, xs = np.nonzero(hole)
        H, W = hole.shape
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        crop, hc = rgb[y0:y1, x0:x1], hole[y0:y1, x0:x1]
        h, w = hc.shape
        s = min(1.0, max_side / max(h, w))
        ih, iw = int(np.ceil(h * s / 8) * 8), int(np.ceil(w * s / 8) * 8)
        ci = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_AREA)
        mi = (cv2.resize(hc.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST) > 0)
        mi = cv2.dilate(mi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        x = torch.from_numpy(ci).permute(2, 0, 1)[None].float().div(255).to(self.device)
        m = torch.from_numpy(mi)[None, None].float().to(self.device)
        t = time.perf_counter()
        with torch.inference_mode():
            y = self.model(x, m).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["infer_s"] = time.perf_counter() - t
        y = cv2.resize((y * 255).round().astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
        out = rgb.copy()
        sub = out[y0:y1, x0:x1]
        sub[hc] = y[hc]
        return out

    def unload(self):
        import gc
        import torch
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ merge
def merge_restored(part_rgba: np.ndarray, filled_rgb: np.ndarray, target: np.ndarray,
                   fill_alpha: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Merged part = original visible part pixels (unchanged) + generated pixels inside target.
    Generated alpha = `fill_alpha` (default: median of the part's interior alpha, i.e. 252/253 here).
    Returns (merged_rgba, generated_mask)."""
    vis = part_rgba[..., 3] > 0
    gen = target & ~vis
    if fill_alpha is None:
        inner = part_rgba[..., 3][part_rgba[..., 3] >= 200]
        fill_alpha = int(np.median(inner)) if inner.size else 255
    out = part_rgba.copy()
    out[gen, :3] = filled_rgb[gen]
    out[gen, 3] = fill_alpha
    return out, gen
