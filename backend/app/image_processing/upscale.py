"""Phase 4: RGBA upscaling (classical + AI via spandrel), alpha handling, tiling.

Output is a NEW working image; originals are never modified.
RGB and alpha are processed separately:
  rgb_prep  : 'naive' (transparent RGB as stored = black) | 'bleed' (nearest visible colour pushed into
              transparent area before upscaling -> avoids dark/white fringes)
  alpha     : 'lanczos' | 'bicubic' | 'model' (alpha run through the same AI model as greyscale)
  opaque_fix: False keeps upscaled alpha as is (original interior is 252-253);
              True additionally writes alpha>=250 -> 255 (separate, clearly named variant)
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from PIL import Image


def bleed_rgb(rgba: np.ndarray, min_alpha: int = 16) -> np.ndarray:
    """RGB where alpha < min_alpha is replaced with the colour of the nearest pixel with alpha >= min_alpha."""
    a = rgba[..., 3]
    src = (a >= min_alpha).astype(np.uint8)
    if src.all():
        return rgba[..., :3].copy()
    # distance transform labels: nearest zero pixel of (1 - src) i.e. nearest source pixel
    dist, labels = cv2.distanceTransformWithLabels(1 - src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(src)  # raster order == label order (1..N) for DIST_LABEL_PIXEL
    order = np.argsort(ys * rgba.shape[1] + xs)
    ys, xs = ys[order], xs[order]
    idx = labels - 1
    out = rgba[..., :3].copy()
    fill = src == 0
    out[fill] = rgba[ys[idx[fill]], xs[idx[fill]], :3]
    return out


def resize_classic(arr: np.ndarray, size, method: str) -> np.ndarray:
    m = {"bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS, "nearest": Image.NEAREST}[method]
    if arr.ndim == 2:
        return np.array(Image.fromarray(arr).resize(size, m))
    return np.array(Image.fromarray(arr).resize(size, m))


class SpandrelUpscaler:
    """Any spandrel-supported SR model (ESRGAN / Real-ESRGAN compact / Real-CUGAN ...). Tiled."""

    def __init__(self, path, device="auto", tile=384, overlap=32, half=True):
        from app.utils.device import resolve_device
        self.path, self.device = str(path), resolve_device(device)
        self.tile, self.overlap = tile, overlap
        self.half = half and self.device == "cuda"
        self.timings = {}

    def load(self):
        import torch
        from spandrel import ModelLoader
        t = time.perf_counter()
        d = ModelLoader().load_from_file(self.path)
        self.scale = d.scale
        self.arch = d.architecture.name if hasattr(d.architecture, "name") else str(d.architecture)
        m = d.model.eval().to(self.device)
        if self.half and d.supports_half:
            m = m.half()
        else:
            self.half = False
        self.model = m
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["load_s"] = time.perf_counter() - t
        return self

    def upscale(self, rgb: np.ndarray) -> np.ndarray:
        """rgb uint8 (H,W,3) -> uint8 (H*s, W*s, 3). Overlapping tiles, linear feathered blend."""
        import torch
        H, W = rgb.shape[:2]
        s, T, O = self.scale, self.tile, self.overlap
        out = np.zeros((H * s, W * s, 3), np.float32)
        wsum = np.zeros((H * s, W * s, 1), np.float32)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        step = T - 2 * O
        self.tiles = 0
        for y0 in range(0, H, step):
            for x0 in range(0, W, step):
                ya, xa = max(0, y0 - O), max(0, x0 - O)
                yb, xb = min(H, y0 + step + O), min(W, x0 + step + O)
                inp = x[:, :, ya:yb, xa:xb].to(self.device)
                if self.half:
                    inp = inp.half()
                with torch.inference_mode():
                    res = self.model(inp).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                h, w = res.shape[:2]
                # feather weights: ramp over the overlap on inner borders
                wy = np.ones(h, np.float32)
                wx = np.ones(w, np.float32)
                r = O * s
                if ya > 0:
                    wy[:r] = np.linspace(0, 1, r, endpoint=False) + 1e-3
                if yb < H:
                    wy[-r:] = np.linspace(1, 0, r, endpoint=False) + 1e-3
                if xa > 0:
                    wx[:r] = np.linspace(0, 1, r, endpoint=False) + 1e-3
                if xb < W:
                    wx[-r:] = np.linspace(1, 0, r, endpoint=False) + 1e-3
                wgt = (wy[:, None] * wx[None, :])[..., None]
                out[ya * s:ya * s + h, xa * s:xa * s + w] += res * wgt
                wsum[ya * s:ya * s + h, xa * s:xa * s + w] += wgt
                self.tiles += 1
        if self.device == "cuda":
            torch.cuda.synchronize()
        return np.clip(np.rint(out / np.maximum(wsum, 1e-6) * 255), 0, 255).astype(np.uint8)

    def unload(self):
        import gc
        import torch
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def upscale_rgba(rgba: np.ndarray, target_scale: int, method: str, model: SpandrelUpscaler | None = None,
                 rgb_prep: str = "bleed", alpha_mode: str = "lanczos") -> tuple[np.ndarray, dict]:
    """Return (RGBA uint8 at exactly target_scale x original size, info)."""
    H, W = rgba.shape[:2]
    size = (W * target_scale, H * target_scale)
    rgb_in = bleed_rgb(rgba) if rgb_prep == "bleed" else rgba[..., :3]
    info = {"method": method, "target_scale": target_scale, "rgb_prep": rgb_prep, "alpha_mode": alpha_mode}
    t = time.perf_counter()
    if model is None:
        rgb = resize_classic(rgb_in, size, method)
        info["model_native_scale"] = None
        info["post_resize"] = None
    else:
        rgb = model.upscale(np.ascontiguousarray(rgb_in))
        info["model_native_scale"] = model.scale
        info["tiles"] = model.tiles
        if rgb.shape[1] != size[0]:
            info["post_resize"] = f"lanczos {rgb.shape[1]}x{rgb.shape[0]} -> {size[0]}x{size[1]}"
            rgb = resize_classic(rgb, size, "lanczos")
        else:
            info["post_resize"] = None
    info["rgb_s"] = time.perf_counter() - t
    t = time.perf_counter()
    if alpha_mode == "model" and model is not None:
        a3 = np.repeat(rgba[..., 3:4], 3, axis=2)
        al = model.upscale(np.ascontiguousarray(a3)).mean(axis=2)
        if al.shape[1] != size[0]:
            al = resize_classic(al.astype(np.uint8), size, "lanczos")
        alpha = np.clip(np.rint(al), 0, 255).astype(np.uint8)
    else:
        alpha = resize_classic(rgba[..., 3], size, "bicubic" if alpha_mode == "bicubic" else "lanczos")
    info["alpha_s"] = time.perf_counter() - t
    out = np.dstack([rgb, alpha])
    out[alpha == 0, :3] = 0
    return out, info


def opaque_fix(rgba: np.ndarray, threshold: int = 250) -> np.ndarray:
    """Separate variant: interior alpha >= threshold -> 255. Never applied implicitly."""
    out = rgba.copy()
    out[out[..., 3] >= threshold, 3] = 255
    return out


def consistency(original: np.ndarray, upscaled: np.ndarray) -> dict:
    """Downscale the result back to the original size (area) and compare on visible pixels.
    A design-preservation proxy: big errors mean the upscale changed colours/shapes."""
    H, W = original.shape[:2]
    back = cv2.resize(upscaled, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    o = original.astype(np.float32)
    vis = original[..., 3] >= 128
    d = np.abs(back[..., :3] - o[..., :3])[vis]
    mse = float((d ** 2).mean())
    return {"rgb_mae": round(float(d.mean()), 3), "rgb_psnr_db": round(10 * np.log10(255 ** 2 / max(mse, 1e-9)), 2),
            "alpha_mae": round(float(np.abs(back[..., 3] - o[..., 3]).mean()), 3)}


def fringe(original: np.ndarray, upscaled: np.ndarray) -> dict:
    """Edge-band colour check: on semi-transparent edge pixels (32<=a<=224 after downscale back),
    compare luminance with the original. Negative = darker fringe (black halo), positive = lighter."""
    H, W = original.shape[:2]
    back = cv2.resize(upscaled, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = original[..., 3]
    band = (a >= 32) & (a <= 224)
    lum = lambda x: x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114  # noqa: E731
    dl = (lum(back) - lum(original.astype(np.float32)))[band]
    return {"edge_pixels": int(band.sum()), "edge_luma_shift_mean": round(float(dl.mean()), 2),
            "edge_luma_abs_mean": round(float(np.abs(dl).mean()), 2)}
