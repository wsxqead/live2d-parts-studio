"""Optional mask refinement operations. Every op returns a NEW array; inputs are
never modified. Binary masks are bool (H, W); soft masks are uint8 0..255."""
from __future__ import annotations

import cv2
import numpy as np


def _u8(m):
    return m.astype(np.uint8) * 255 if m.dtype == bool else m


def union(*ms):
    return np.logical_or.reduce([m.astype(bool) for m in ms])


def intersect(*ms):
    return np.logical_and.reduce([m.astype(bool) for m in ms])


def subtract(a, b):
    return a.astype(bool) & ~b.astype(bool)


def add_region(m, region):
    return union(m, region)


def remove_region(m, region):
    return subtract(m, region)


def remove_small(m, min_area=64, fill_holes_below=0):
    """Drop connected components smaller than min_area px; optionally fill holes
    smaller than fill_holes_below px. Never touches large structures, so thin
    hair strands that are connected to the main body survive."""
    m = m.astype(bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    out = keep[lab]
    if fill_holes_below > 0:
        inv = ~out
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4)
        H, W = m.shape
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            touches_border = x == 0 or y == 0 or x + w == W or y + h == H
            if a < fill_holes_below and not touches_border:
                out[lab == i] = True
    return out


def _kernel(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(m, radius=1):
    return cv2.dilate(_u8(m.astype(bool)), _kernel(radius)) > 0


def erode(m, radius=1):
    return cv2.erode(_u8(m.astype(bool)), _kernel(radius)) > 0


def feather(m, radius=1.0):
    """Soft edge (uint8). Only pixels near the boundary change; the interior
    stays 255 so fully-selected pixels remain byte-identical to the original."""
    b = m.astype(bool)
    soft = cv2.GaussianBlur(_u8(b).astype(np.float32), (0, 0), radius)
    inner = erode(b, max(1, int(np.ceil(radius * 2))))
    soft[inner] = 255.0
    return np.clip(np.rint(soft), 0, 255).astype(np.uint8)


def restrict_to_alpha(m, alpha, threshold=0):
    """Clip a binary mask to where the original is not fully transparent."""
    return m.astype(bool) & (alpha > threshold)


REFINE_OPS = {
    "remove_small": remove_small, "dilate": dilate, "erode": erode,
}


def apply_refinements(mask, steps):
    """steps: [{"op": "remove_small", "min_area": 64}, {"op": "dilate", "radius": 1}, ...]
    Returns (binary_mask, soft_mask_or_None)."""
    m, soft = mask.astype(bool), None
    for s in steps:
        s = dict(s)
        op = s.pop("op")
        if op == "feather":
            soft = feather(m, **s)
        else:
            m = REFINE_OPS[op](m, **s)
    return m, soft
