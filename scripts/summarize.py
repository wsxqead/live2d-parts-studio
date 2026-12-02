"""Collect benchmark numbers into markdown tables (+ CPU-vs-GPU mask agreement, not accuracy).

python scripts/summarize.py --character hukseol
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--character", required=True)
a = ap.parse_args()
bench = ROOT / "workspace" / a.character / "benchmarks"
rows = json.loads((bench / "summary.json").read_text(encoding="utf-8"))
f = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"  # noqa: E731
out = ["| run | device | load s | embed (full img) s | mask/parse s (mean) | refine s (mean) | GPU peak alloc MiB | RAM peak MiB |",
       "|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r.get("run") or f"{r['model']}__{r['device']}")):
    if not r.get("ok"):
        out.append(f"| {r.get('run') or r['model']} | {r['device']} | FAILED | | | | | |")
        continue
    out.append(f"| {r.get('run') or r['model'] + '__' + r['device']} | {r.get('device_resolved')} | {f(r.get('load_s'))} | "
               f"{f(r.get('embed_full_s'), 3)} | {f(r.get('first_mask_mean_s'), 3)} | {f(r.get('refine_mask_mean_s'), 3)} | "
               f"{f(r.get('gpu_peak_alloc_mib'), 0)} | {f(r.get('rss_peak_mib'), 0)} |")

# CPU vs GPU agreement per model (same prompts)
agree = ["", "| model | parts | mean IoU cpu↔cuda | min IoU (part) |", "|---|---|---|---|"]
for m in ["sam2.1_tiny", "sam2.1_small", "mobilesam", "seethrough_parser"]:
    g, c = bench / f"{m}__cuda", bench / f"{m}__cpu"
    if not (g.exists() and c.exists()):
        continue
    ious = {}
    for p in sorted(g.glob("*.mask.png")):
        if ".alt" in p.name or not (c / p.name).exists():
            continue
        x = np.array(Image.open(p)) > 0
        y = np.array(Image.open(c / p.name)) > 0
        u = (x | y).sum()
        if u:
            ious[p.name.replace(".mask.png", "")] = (x & y).sum() / u
    if ious:
        k = min(ious, key=ious.get)
        agree.append(f"| {m} | {len(ious)} | {np.mean(list(ious.values())):.3f} | {ious[k]:.3f} ({k}) |")
md = "\n".join(out + agree) + "\n"
(bench / "summary.md").write_text(md, encoding="utf-8")
print(md)
