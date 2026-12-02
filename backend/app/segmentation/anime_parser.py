"""See-through body-part parser (SAM-HQ ViT-H fine-tuned, 19 anime classes).

Automatic (no prompts). Code: shitagaki-lab/see-through (Apache-2.0), weights:
HF 24yearsold/l2d_sam_iter2 checkpoint-18000.pt (Apache-2.0).
The repo checkout location comes from local.json "see_through_dir" or env L2D_SEE_THROUGH_DIR.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from app.config import _local_config, models_dir

CLASSES = ['hair', 'headwear', 'face', 'eyes', 'eyewear', 'ears', 'earwear', 'nose', 'mouth',
           'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear', 'footwear',
           'tail', 'wings', 'objects']  # VALID_BODY_PARTS_V2 in see-through
CKPT = "see-through-l2d_sam_iter2/checkpoint-18000.pt"


def _repo() -> Path:
    v = os.environ.get("L2D_SEE_THROUGH_DIR") or _local_config().get("see_through_dir")
    if not v:
        raise RuntimeError("set see_through_dir in local.json")
    return Path(v)


class AnimeParser:
    name = "seethrough_parser"
    version = "l2d_sam_iter2 checkpoint-18000 (SAM-HQ ViT-H, 19 classes)"
    license = "Apache-2.0 (code + weights)"

    def __init__(self, device="auto"):
        from app.utils.device import resolve_device
        self.device = resolve_device(device)
        self.timings = {}
        self._m = None

    def load(self):
        import torch
        common = str(_repo() / "common")
        if common not in sys.path:
            sys.path.insert(0, common)
        from modules.semanticsam import SemanticSam
        from utils.torch_utils import init_model_from_pretrained
        t = time.perf_counter()
        m = init_model_from_pretrained(pretrained_model_name_or_path=str(models_dir() / CKPT),
                                       module_cls=SemanticSam, download_from_hf=False,
                                       model_args=dict(class_num=len(CLASSES)))
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._m = m.to(device=self.device, dtype=dtype).eval()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["load_s"] = time.perf_counter() - t
        return self

    def parse(self, rgb: np.ndarray) -> dict:
        """Returns {class: bool mask (H, W)} at original resolution + timing."""
        import torch
        t = time.perf_counter()
        with torch.inference_mode():
            preds = self._m.inference(rgb)[0]
            masks = (preds > 0).to("cpu").numpy()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["parse_s"] = time.perf_counter() - t
        return {c: masks[i] for i, c in enumerate(CLASSES)}

    def unload(self):
        import gc
        import torch
        self._m = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
