"""Run the See-through automatic 19-class parser on a character.

Writes workspace/<char>/benchmarks/seethrough_parser__<device>/
   cls_<class>.mask.png       every class
   <part_id>.mask.png         for parts in prompts.json with "parser_class" (optionally clipped to "box"
                              and split by "parser_side": "L"/"R" = character's own left/right)
   result.json  and merges an entry into benchmarks/summary.json
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import char_dir  # noqa: E402
from app.image_processing.original import find_original, image_info, load_rgba  # noqa: E402
from app.image_processing.parts import save_png  # noqa: E402


def merge_summary(bench: Path, entry: dict):
    sp = bench / "summary.json"
    rows = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else []
    rows = [r for r in rows if not (r.get("model") == entry["model"] and r.get("device") == entry["device"])]
    rows.append(entry)
    sp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    import psutil
    import torch
    from app.segmentation.anime_parser import AnimeParser
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cd = char_dir(a.character)
    orig = find_original(a.character)
    info = image_info(orig)
    rgba = load_rgba(orig)
    al = rgba[..., 3:4].astype(np.float32) / 255
    rgb = np.clip(rgba[..., :3] * al + 255 * (1 - al), 0, 255).astype(np.uint8)

    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.05)

    threading.Thread(target=sampler, daemon=True).start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    p = AnimeParser(a.device).load()
    masks = p.parse(rgb)
    first = p.timings["parse_s"]
    masks = p.parse(rgb)  # second (warm) run
    res = {"model": p.name, "device": a.device, "device_resolved": p.device, "model_version": p.version,
           "license": p.license, "load_s": round(p.timings["load_s"], 3),
           "embed_full_s": round(first, 3), "first_mask_mean_s": round(p.timings["parse_s"], 3),
           "refine_mask_mean_s": None, "note": "automatic; embed_full_s = first full parse, first_mask_mean_s = warm parse"}
    if p.device == "cuda":
        res["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stop.set()
    res["rss_peak_mib"] = round(peak[0] / 2**20, 1)
    out = cd / "benchmarks" / f"{p.name}__{a.device}"
    out.mkdir(parents=True, exist_ok=True)
    alpha = rgba[..., 3] > 0
    res["classes"] = {}
    for c, m in masks.items():
        m = m & alpha
        res["classes"][c] = int(m.sum())
        save_png(m, out / f"cls_{c}.mask.png")
    spec_p = cd / "prompts.json"
    res["parts"] = {}
    if spec_p.exists():
        H, W = alpha.shape
        for part in json.loads(spec_p.read_text(encoding="utf-8"))["parts"]:
            cls = part.get("parser_class")
            if not cls:
                continue
            m = np.logical_or.reduce([masks[c] for c in ([cls] if isinstance(cls, str) else cls)]) & alpha
            if part.get("box"):
                x0, y0, x1, y1 = (int(v) for v in part["box"])
                clip = np.zeros_like(m)
                clip[max(0, y0):y1, max(0, x0):x1] = True
                m &= clip
            save_png(m, out / f"{part['id']}.mask.png")
            res["parts"][part["id"]] = {"mask_pixels": int(m.sum()), "from": cls}
    (out / "result.json").write_text(json.dumps({**res, "image": info}, indent=2, ensure_ascii=False), encoding="utf-8")
    merge_summary(cd / "benchmarks", {k: v for k, v in res.items() if k not in ("classes", "parts")} | {"ok": True,
                  "process_wall_s": round(time.perf_counter() - t0, 2)})
    print(json.dumps({k: v for k, v in res.items() if k != "parts"}, indent=1))


if __name__ == "__main__":
    main()
