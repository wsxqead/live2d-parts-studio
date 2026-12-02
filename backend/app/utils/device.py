"""Execution-device selection: auto | cuda | cpu, with CPU fallback."""
import warnings


def resolve_device(requested: str = "auto") -> str:
    requested = (requested or "auto").lower()
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be auto|cuda|cpu, got {requested!r}")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        ok = torch.cuda.is_available()
    except Exception:  # torch missing / broken CUDA runtime
        ok = False
    if ok:
        return "cuda"
    if requested == "cuda":
        warnings.warn("CUDA requested but unavailable; falling back to CPU")
    return "cpu"
