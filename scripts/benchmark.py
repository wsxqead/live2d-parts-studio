"""Phase 1 benchmark: every model x device in its own subprocess (clean memory).

python scripts/benchmark.py --character hukseol [--models sam2.1_tiny,mobilesam] [--devices cuda,cpu]

Reads  workspace/<char>/prompts.json
Writes workspace/<char>/benchmarks/<model>__<device>/<part>.mask.png (+ .alt candidates)
       workspace/<char>/benchmarks/<model>__<device>/result.json
       workspace/<char>/benchmarks/summary.json
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def run_one(character, model, device, out_dir, bg=255):
    import numpy as np
    import psutil
    import torch
    from app.config import char_dir
    from app.image_processing.original import find_original, image_info, load_rgba
    from app.image_processing.parts import save_png
    from app.segmentation.backends import create
    from app.segmentation.base import Prompt, crop_for_box

    proc = psutil.Process()
    peak_rss = [proc.memory_info().rss]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak_rss[0] = max(peak_rss[0], proc.memory_info().rss)
            time.sleep(0.05)

    threading.Thread(target=sampler, daemon=True).start()
    rss0 = proc.memory_info().rss
    spec = json.loads((char_dir(character) / "prompts.json").read_text(encoding="utf-8"))
    orig_path = find_original(character)
    info = image_info(orig_path)
    rgba = load_rgba(orig_path)
    rgb = rgba[..., :3].copy()
    # flatten transparent background to white so SAM sees the silhouette consistently
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = np.clip(rgb * a + bg * (1 - a), 0, 255).astype(np.uint8)

    res = {"model": model, "device": device, "image": info, "parts": {}, "flatten_bg": bg}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        res["gpu_free_mib_start"] = torch.cuda.mem_get_info()[0] // 2**20
    seg = create(model, device).load()
    res["device_resolved"] = seg.device
    res["model_version"], res["license"] = seg.version, seg.license
    res["load_s"] = round(seg.timings["load_s"], 3)
    res["embed_full_s"] = round(seg.set_image(rgb, info["sha256"]), 3)
    # second call proves the embedding is reused (should be 0)
    res["embed_reuse_s"] = round(seg.set_image(rgb, info["sha256"]), 4)

    for p in spec["parts"]:
        pid = p["id"]
        r = {}
        crop = None
        if p.get("crop") and p.get("box"):
            crop = crop_for_box(p["box"], rgb.shape, margin=p.get("crop_margin", 0.6))
            r["crop"] = crop
            r["embed_crop_s"] = round(seg.set_image(rgb, info["sha256"], crop=crop), 3)
        else:
            seg.set_image(rgb, info["sha256"])
        prompt = Prompt(p.get("positive", []), p.get("negative", []), p.get("box"))
        t = time.perf_counter()
        cands = seg.predict(prompt, multimask=True)
        r["first_mask_s"] = round(time.perf_counter() - t, 4)
        best = cands[0]
        r["scores"] = [round(c.score, 4) for c in cands]
        ref = p.get("refine")
        if ref:
            prompt2 = Prompt(prompt.positive + ref.get("positive", []), prompt.negative + ref.get("negative", []), prompt.box)
            t = time.perf_counter()
            cands2 = seg.predict(prompt2, multimask=False, prev_logits=best.logits)
            r["refine_mask_s"] = round(time.perf_counter() - t, 4)
            best = cands2[0]
            r["refined_score"] = round(best.score, 4)
        save_png(best.mask, out_dir / f"{pid}.mask.png")
        for i, c in enumerate(cands[1:], 1):
            save_png(c.mask, out_dir / f"{pid}.alt{i}.mask.png")
        r["mask_pixels"] = int(best.mask.sum())
        res["parts"][pid] = r

    if device == "cuda" and seg.device == "cuda":
        res["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        res["gpu_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    stop.set()
    res["rss_start_mib"] = round(rss0 / 2**20, 1)
    res["rss_peak_mib"] = round(peak_rss[0] / 2**20, 1)
    seg.unload()
    ts = [v["first_mask_s"] for v in res["parts"].values()]
    rs = [v["refine_mask_s"] for v in res["parts"].values() if "refine_mask_s" in v]
    res["first_mask_mean_s"] = round(sum(ts) / len(ts), 4) if ts else None
    res["refine_mask_mean_s"] = round(sum(rs) / len(rs), 4) if rs else None
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def run_name(m, d, bg):
    return f"{m}__{d}" + ("" if bg == 255 else f"__bg{bg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--models", default="sam2.1_tiny,sam2.1_small,mobilesam")
    ap.add_argument("--devices", default="cuda,cpu")
    ap.add_argument("--worker", nargs=2, metavar=("MODEL", "DEVICE"))
    ap.add_argument("--bg", type=int, default=255, help="grey level the transparent background is flattened to")
    a = ap.parse_args()
    bench = ROOT / "workspace" / a.character / "benchmarks"
    if a.worker:
        m, d = a.worker
        out = bench / run_name(m, d, a.bg)
        out.mkdir(parents=True, exist_ok=True)
        run_one(a.character, m, d, out, a.bg)
        return
    summary = []
    for m in a.models.split(","):
        for d in a.devices.split(","):
            t = time.perf_counter()
            print(f"== {m} on {d}", flush=True)
            r = subprocess.run([sys.executable, __file__, "--character", a.character, "--worker", m, d, "--bg", str(a.bg)],
                               capture_output=True, text=True)
            wall = round(time.perf_counter() - t, 2)
            rp = bench / run_name(m, d, a.bg) / "result.json"
            if r.returncode == 0 and rp.exists():
                res = json.loads(rp.read_text(encoding="utf-8"))
                res.pop("parts")
                res.pop("image")
                summary.append({**res, "run": run_name(m, d, a.bg), "process_wall_s": wall, "ok": True})
                print(json.dumps(summary[-1]), flush=True)
            else:
                err = (r.stderr or "")[-2000:]
                summary.append({"model": m, "device": d, "run": run_name(m, d, a.bg), "ok": False,
                                "error": err, "process_wall_s": wall})
                print("FAILED", err, flush=True)
    bench.mkdir(parents=True, exist_ok=True)
    sp = bench / "summary.json"
    old = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else []
    key = lambda r: r.get("run") or f"{r.get('model')}__{r.get('device')}"  # noqa: E731
    done = {key(r) for r in summary}
    merged = [r for r in old if key(r) not in done] + summary
    sp.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
