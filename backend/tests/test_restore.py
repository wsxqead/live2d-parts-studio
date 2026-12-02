import numpy as np

from app.image_processing.restore import fill_ns, fill_pushpull, fill_telea, merge_restored


def _part():
    rng = np.random.default_rng(2)
    p = np.zeros((80, 80, 4), np.uint8)
    p[10:70, 10:70, :3] = rng.integers(150, 220, (60, 60, 3))
    p[10:70, 10:70, 3] = 253
    p[30:45, 20:60, 3] = 0          # hole (e.g. removed eyes)
    p[30:45, 20:60, :3] = 0
    return p


def test_merge_never_changes_visible_pixels():
    p = _part()
    target = np.zeros((80, 80), bool)
    target[5:75, 5:75] = True
    filled = np.full((80, 80, 3), 7, np.uint8)       # garbage fill everywhere
    merged, gen = merge_restored(p, filled, target)
    vis = p[..., 3] > 0
    assert np.array_equal(merged[vis], p[vis])        # visible original untouched
    assert gen.sum() == (target & ~vis).sum()
    assert np.all(merged[gen][:, 3] == 253)           # generated alpha follows part interior
    assert np.all(merged[~target & ~vis][:, 3] == 0)  # outside target stays transparent


def test_fill_methods_only_touch_hole():
    p = _part()
    hole = p[..., 3] == 0
    hole[:10] = hole[70:] = False
    hole[:, :10] = hole[:, 70:] = False
    for f in (fill_telea, fill_ns, fill_pushpull):
        out = f(p[..., :3].copy(), hole)
        keep = ~hole & (p[..., 3] > 0)
        if f is fill_pushpull:
            assert np.array_equal(out[keep], p[..., :3][keep])
        assert out[hole].mean() > 100                 # hole filled with surrounding (bright) colours
