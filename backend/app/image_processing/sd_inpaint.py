"""Stable Diffusion 1.5 inpainting (official stable-diffusion-v1-5/stable-diffusion-inpainting, fp16).

Runs locally from the HF cache under <env>/hf_cache (HF_HOME). No safety checker files were downloaded,
so the pipeline is created with safety_checker=None (local research use).
Generated content is NEW imagery, not the hidden original.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
_PIPE = {}


def _hf_home():
    from app.config import _local_config, models_dir
    v = os.environ.get("HF_HOME") or _local_config().get("hf_home")
    return v or str(Path(models_dir()).parent / "hf_cache")


def load(device="cuda"):
    if device in _PIPE:
        return _PIPE[device]
    os.environ.setdefault("HF_HOME", _hf_home())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    t = time.perf_counter()
    dtype = torch.float16 if device == "cuda" else torch.float32
    snaps = sorted((Path(os.environ["HF_HOME"]) / "hub" / ("models--" + REPO.replace("/", "--")) / "snapshots").iterdir())
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(snaps[-1]), variant="fp16", torch_dtype=dtype,
                                                          safety_checker=None, requires_safety_checker=False)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    _PIPE[device] = (pipe, time.perf_counter() - t)
    return _PIPE[device]


def sd_inpaint(rgb: np.ndarray, hole: np.ndarray, prompt: str,
               negative: str = "hair, eyes, eyebrows, text, watermark, lowres, blurry, extra lines",
               device: str = "cuda", side: int = 512, steps: int = 30, guidance: float = 7.0, seed: int = 0):
    """Inpaint `hole` of an RGB crop. The crop is resized so its long side == `side` (multiple of 8);
    result resized back and only hole pixels replaced."""
    import torch
    from PIL import Image
    from app.utils.device import resolve_device
    device = resolve_device(device)
    pipe, load_s = load(device)
    h, w = hole.shape
    s = side / max(h, w)
    ih, iw = int(round(h * s / 8) * 8), int(round(w * s / 8) * 8)
    img = Image.fromarray(cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_AREA))
    mk = cv2.resize(hole.astype(np.uint8) * 255, (iw, ih), interpolation=cv2.INTER_NEAREST)
    mk = cv2.dilate(mk, np.ones((5, 5), np.uint8))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    g = torch.Generator(device=device).manual_seed(seed)
    out = pipe(prompt=prompt, negative_prompt=negative, image=img, mask_image=Image.fromarray(mk),
               height=ih, width=iw, num_inference_steps=steps, guidance_scale=guidance, generator=g).images[0]
    dt = time.perf_counter() - t
    res = cv2.resize(np.array(out), (w, h), interpolation=cv2.INTER_CUBIC)
    filled = rgb.copy()
    filled[hole] = res[hole]
    info = {"model": REPO, "load_s": round(load_s, 2), "infer_s": round(dt, 2), "steps": steps, "seed": seed,
            "guidance": guidance, "work_size": [iw, ih], "prompt": prompt, "negative": negative}
    if device == "cuda":
        info["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return filled, info
