import numpy as np
import pytest

from app.image_processing.upscale import SpandrelUpscaler, bleed_rgb, consistency, opaque_fix, upscale_rgba


def test_bleed_nearest_colour():
    img = np.zeros((40, 60, 4), np.uint8)
    img[5:15, 5:15] = (255, 0, 0, 255)       # red block (top-left)
    img[25:35, 45:55] = (0, 0, 255, 255)     # blue block (bottom-right)
    out = bleed_rgb(img)
    assert tuple(out[0, 0]) == (255, 0, 0)    # nearest is red
    assert tuple(out[39, 59]) == (0, 0, 255)  # nearest is blue
    assert np.array_equal(out[5:15, 5:15], img[5:15, 5:15, :3])  # visible untouched


class _Nearest:
    """Stand-in for a spandrel model: deterministic nearest x2."""
    def __call__(self, x):
        import torch
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")


@pytest.mark.parametrize("tile,overlap", [(64, 8), (100, 16), (512, 32)])
def test_tiling_is_seamless(tile, overlap):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (150, 230, 3), dtype=np.uint8)
    up = SpandrelUpscaler.__new__(SpandrelUpscaler)
    up.device, up.half, up.scale, up.tile, up.overlap, up.model = "cpu", False, 2, tile, overlap, _Nearest()
    res = up.upscale(rgb)
    ref = np.repeat(np.repeat(rgb, 2, 0), 2, 1)
    assert res.shape == ref.shape
    assert np.abs(res.astype(int) - ref).max() <= 1      # no tile seams


def test_upscale_rgba_classic_keeps_alpha_semantics():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (50, 40, 4), dtype=np.uint8)
    img[..., 3] = 252
    img[:10, :, 3] = 0
    out, info = upscale_rgba(img, 2, "lanczos")
    assert out.shape == (100, 80, 4)
    assert out[30:, :, 3].max() <= 253           # interior alpha NOT forced to 255
    assert np.all(out[out[..., 3] == 0][:, :3] == 0)
    assert opaque_fix(out)[60, 40, 3] == 255     # only the explicit variant changes it
    c = consistency(img, out)
    assert c["alpha_mae"] < 3
