"""Concrete segmentation backends: SAM 2.1 (tiny/small) and MobileSAM."""
from __future__ import annotations

import numpy as np

from app.config import models_dir
from app.segmentation.base import Segmenter


class Sam2Segmenter(Segmenter):
    license = "Apache-2.0 (facebookresearch/sam2)"
    _VARIANTS = {
        "sam2.1_tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
        "sam2.1_small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    }

    def __init__(self, variant="sam2.1_tiny", device="auto"):
        super().__init__(device)
        self.name = variant
        self.version = "SAM 2.1 (092824 checkpoint)"
        self._cfg, self._ckpt = self._VARIANTS[variant]

    def _load(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        model = build_sam2(self._cfg, str(models_dir() / self._ckpt), device=self.device)
        self._m_predictor = SAM2ImagePredictor(model)

    def _embed(self, rgb):
        import torch
        with torch.inference_mode(), self._autocast():
            self._m_predictor.set_image(rgb)

    def _predict(self, pc, pl, box, multimask, prev_logits):
        import torch
        with torch.inference_mode(), self._autocast():
            m, s, lg = self._m_predictor.predict(point_coords=pc, point_labels=pl, box=box,
                                                 mask_input=prev_logits, multimask_output=multimask,
                                                 return_logits=False)
        return m, s, lg

    def _autocast(self):
        import contextlib
        import torch
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()


class MobileSamSegmenter(Segmenter):
    license = "Apache-2.0 (ChaoningZhang/MobileSAM)"

    def __init__(self, device="auto"):
        super().__init__(device)
        self.name = "mobilesam"
        self.version = "MobileSAM vit_t (mobile_sam.pt)"

    def _load(self):
        from mobile_sam import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_t"](checkpoint=str(models_dir() / "mobile_sam.pt"))
        sam.to(self.device).eval()
        self._m_predictor = SamPredictor(sam)

    def _embed(self, rgb):
        import torch
        with torch.inference_mode():
            self._m_predictor.set_image(rgb)

    def _predict(self, pc, pl, box, multimask, prev_logits):
        import torch
        with torch.inference_mode():
            return self._m_predictor.predict(point_coords=pc, point_labels=pl, box=box,
                                             mask_input=prev_logits, multimask_output=multimask)


MODELS = ["sam2.1_tiny", "sam2.1_small", "mobilesam"]


def create(model: str, device="auto") -> Segmenter:
    if model.startswith("sam2.1"):
        return Sam2Segmenter(model, device)
    if model == "mobilesam":
        return MobileSamSegmenter(device)
    raise ValueError(f"unknown model {model!r}; available: {MODELS}")
