"""Load the See-through parser on a device and run it once on a blank canvas (load/run/memory only)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import psutil  # noqa: E402
import torch  # noqa: E402
from app.segmentation.anime_parser import AnimeParser  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
if dev == "cuda":
    torch.cuda.reset_peak_memory_stats()
p = AnimeParser(dev).load()
img = np.full((1536, 768, 3), 255, np.uint8)
p.parse(img)
t = time.perf_counter(); p.parse(img); warm = time.perf_counter() - t
mem = round(torch.cuda.max_memory_allocated() / 2**20) if p.device == "cuda" else None
print(f"parser {p.device} load={p.timings['load_s']:.1f}s parse_warm={warm:.2f}s gpu_peak={mem}MiB rss={psutil.Process().memory_info().rss/2**20:.0f}MiB")
