"""PSD round trip on synthetic parts: ag-psd writes, psd-tools reads back."""
import shutil

import numpy as np
import pytest
from PIL import Image

from app.config import PROJECT_ROOT
from app.exporters.psd import verify_psd, write_psd

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node missing")


@pytest.fixture
def tdir():
    d = PROJECT_ROOT / "workspace" / "_pytest_psd"
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_psd_roundtrip(tdir):
    rng = np.random.default_rng(1)
    H, W = 240, 160
    orig = rng.integers(0, 256, (H, W, 4), dtype=np.uint8)
    orig[..., 3] = 255
    orig[:, :10, 3] = 0
    orig[:, 10:20, 3] = 90  # semi-transparent strip
    Image.fromarray(orig).save(tdir / "orig.png")
    specs = {"a": (slice(5, 60), slice(5, 70)), "b": (slice(100, 200), slice(50, 150)), "c": (slice(30, 40), slice(120, 130))}
    for k, (ys, xs) in specs.items():
        p = np.zeros_like(orig)
        p[ys, xs] = orig[ys, xs]
        p[p[..., 3] == 0] = 0
        Image.fromarray(p).save(tdir / f"{k}.part.png")
    rel = lambda n: f"workspace/_pytest_psd/{n}"
    manifest = {"width": W, "height": H, "output": rel("out.psd"), "layers": [
        {"name": "Top_A", "png": rel("a.part.png")},
        {"name": "Eyes", "group": True, "children": [
            {"name": "Eye_L", "png": rel("c.part.png")}]},
        {"name": "Body", "png": rel("b.part.png")},
        {"name": "Reference_Original", "png": rel("orig.png"), "hidden": True, "locked": True},
    ]}
    info = write_psd(manifest, tdir / "manifest.json")
    assert info["layers"] == 4
    res = verify_psd(tdir / "out.psd", manifest)
    c = res["checks"]
    assert c["canvas"] and c["color_mode_rgb"] and c["depth_8bit"]
    assert c["layer_count"] and c["layer_names_and_order"], res
    assert c["groups"] == ["Eyes"]
    assert c["positions_match"], res["layers"]
    assert c["pixels_and_alpha_match"], res["layers"]
    assert c["reference_hidden"] is True
