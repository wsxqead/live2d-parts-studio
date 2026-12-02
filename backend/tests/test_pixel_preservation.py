"""Phase 2 quality checks.

Unit tests use a synthetic RGBA fixture (test data only — not a character
substitute). `test_real_parts` checks every part actually written to
workspace/*/parts against its untouched original.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.config import PROJECT_ROOT, WORKSPACE
from app.image_processing import masks as M
from app.image_processing.original import image_info, load_rgba, sha256
from app.image_processing.parts import bbox, compose_alpha, extract_part, write_part
from app.segmentation.base import Prompt, crop_for_box


@pytest.fixture
def rgba():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (301, 203, 4), dtype=np.uint8)
    img[:40, :, 3] = 0            # fully transparent band
    img[40:60, :, 3] = 128        # semi-transparent band
    img[60:, :, 3] = 255
    return img


@pytest.fixture
def mask():
    m = np.zeros((301, 203), bool)
    m[20:250, 30:170] = True
    return m


def test_binary_part_preserves_pixels(rgba, mask):
    part = extract_part(rgba, mask)
    assert part.shape == rgba.shape and part.dtype == np.uint8
    inside_opaque = mask & (rgba[..., 3] > 0)
    assert np.array_equal(part[inside_opaque], rgba[inside_opaque])      # RGB + alpha byte-identical
    assert np.all(part[~mask][:, 3] == 0)                                 # outside transparent
    assert np.all(part[rgba[..., 3] == 0][:, 3] == 0)                     # original transparency kept
    assert np.array_equal(part[mask][:, 3], rgba[mask][:, 3])             # alpha == original alpha


def test_soft_mask_interior_identical(rgba, mask):
    soft = M.feather(mask, radius=2)
    interior = soft == 255
    assert interior.sum() > 0.8 * mask.sum()
    part = extract_part(rgba, soft)
    sel = interior & (rgba[..., 3] > 0)
    assert np.array_equal(part[sel], rgba[sel])
    edge = (soft > 0) & (soft < 255)
    assert np.all(part[edge][:, 3] <= rgba[edge][:, 3])                   # never more opaque than original
    assert np.array_equal(compose_alpha(rgba[..., 3], np.full(mask.shape, 255, np.uint8)), rgba[..., 3])


def test_mask_ops_do_not_mutate(mask):
    before = mask.copy()
    for f in (lambda m: M.dilate(m, 2), lambda m: M.erode(m, 2), lambda m: M.remove_small(m, 10),
              lambda m: M.feather(m, 1.5), lambda m: M.subtract(m, M.erode(m, 1))):
        f(mask)
    assert np.array_equal(mask, before)


def test_set_ops(mask):
    other = np.zeros_like(mask); other[100:280, 100:200] = True
    assert np.array_equal(M.union(mask, other), mask | other)
    assert np.array_equal(M.intersect(mask, other), mask & other)
    assert np.array_equal(M.subtract(mask, other), mask & ~other)
    assert M.restrict_to_alpha(mask, np.zeros(mask.shape, np.uint8)).sum() == 0


def test_remove_small_keeps_thin_connected_strand():
    m = np.zeros((200, 200), bool)
    m[50:150, 50:150] = True
    m[100, 150:199] = True        # 1-px strand attached to the blob (hair-like)
    m[10:13, 10:13] = True        # 9-px speck
    out = M.remove_small(m, min_area=20)
    assert out[100, 150:199].all() and not out[10:13, 10:13].any()


def test_prompt_crop_mapping():
    p = Prompt(positive=[[110, 220]], negative=[[130, 240]], box=[100, 200, 160, 260])
    pc, pl, bx = p.arrays(offset=(100, 200))
    assert pc.tolist() == [[10, 20], [30, 40]] and pl.tolist() == [1, 0]
    assert bx.tolist() == [0, 0, 60, 60]
    c = crop_for_box([100, 200, 160, 260], (1000, 800))
    assert c[0] <= 100 and c[1] <= 200 and c[2] >= 160 and c[3] >= 260


def test_write_part_roundtrip(tmp_path, rgba, mask, monkeypatch):
    import app.image_processing.parts as P
    monkeypatch.setattr(P, "char_dir", lambda c: tmp_path / c)
    src = tmp_path / "orig.png"
    Image.fromarray(rgba, "RGBA").save(src)
    h0 = sha256(src)
    orig = load_rgba(src)
    info = image_info(src)
    meta = write_part(character="t", part_id="x", part_name="X", original_rgba=orig, original_info=info,
                      raw_mask=mask, model={"name": "test"}, prompt={},
                      refinements=[{"op": "remove_small", "min_area": 4}, {"op": "feather", "radius": 1}],
                      out_dir=tmp_path / "t" / "parts", save_cropped=True)
    assert sha256(src) == h0
    part = np.array(Image.open(tmp_path / "t" / "parts" / "x.part.png"))
    assert part.shape == rgba.shape
    crop = np.array(Image.open(tmp_path / "t" / "parts" / "x.crop.png"))
    b = meta["bbox"]
    assert np.array_equal(part[b["y"]:b["y"] + b["height"], b["x"]:b["x"] + b["width"]], crop)
    assert (tmp_path / "t" / "masks" / "x.mask.png").exists()
    assert (tmp_path / "t" / "masks" / "x.refined-mask.png").exists()
    raw = np.array(Image.open(tmp_path / "t" / "masks" / "x.mask.png")) > 0
    assert np.array_equal(raw, mask)                                      # raw mask preserved unrefined


# ---------------------------------------------------------------- real data
def _real_part_jsons():
    return sorted(WORKSPACE.glob("*/parts/*.json"))


@pytest.mark.parametrize("meta_path", _real_part_jsons(), ids=lambda p: f"{p.parts[-3]}/{p.stem}")
def test_real_parts(meta_path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    orig_path = PROJECT_ROOT / meta["original"]["path"]
    assert sha256(orig_path) == meta["original"]["sha256"], "original changed!"
    orig = load_rgba(orig_path)
    part = np.array(Image.open(PROJECT_ROOT / meta["files"]["part"]))
    assert part.shape == orig.shape, "resolution / canvas mismatch"
    mpath = meta["files"].get("refined_mask") or meta["files"]["mask"]
    mask = np.array(Image.open(PROJECT_ROOT / mpath))
    assert mask.shape == orig.shape[:2], "mask not aligned to original"
    full = (mask == 255) & (orig[..., 3] > 0)
    assert np.array_equal(part[full], orig[full]), "RGB/alpha changed inside fully-selected area"
    assert np.all(part[mask == 0][:, 3] == 0), "outside of part not transparent"
    assert np.all(part[orig[..., 3] == 0][:, 3] == 0), "original transparency not kept"
    bb = bbox(part[..., 3] > 0)
    if meta["bbox"]:
        assert bb == [meta["bbox"]["x"], meta["bbox"]["y"], meta["bbox"]["x"] + meta["bbox"]["width"],
                      meta["bbox"]["y"] + meta["bbox"]["height"]]
