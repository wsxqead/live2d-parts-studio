"""Phase 4 upscale benchmark. Each AI model runs in its own subprocess (clean VRAM measurement).

python scripts/upscale_bench.py --character hukseol --methods lanczos,bicubic,realesrgan-anime6b --scales 2,3,4 [--device cuda]
Writes workspace/<char>/upscale/<char>__<method>__x<scale>__<rgbprep>__alpha-<mode>[__opaquefix].png
       workspace/<char>/upscale/results.json  (merged)
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import char_dir, models_dir, rel  # noqa: E402
from app.image_processing.original import find_original, image_info, load_rgba  # noqa: E402

# name -> weight file under <models_dir>/upscale/
AI_MODELS = {
    "realesrgan-anime6b": "RealESRGAN_x4plus_anime_6B.pth",
    "realesrgan-x4plus": "RealESRGAN_x4plus.pth",
    "realesrgan-animevideov3": "realesr-animevideov3.pth",
    "realcugan-x2-conservative": "up2x-latest-conservative.pth",
    "realcugan-x3-conservative": "up3x-latest-conservative.pth",
    "realcugan-x4-conservative": "up4x-latest-conservative.pth",
    "realcugan-x2-nodenoise": "up2x-latest-no-denoise.pth",
    "realcugan-x4-nodenoise": "up4x-latest-no-denoise.pth",
}
CLASSIC = ["bicubic", "lanczos"]


def fname(ch, method, scale, prep, alpha, fix=False):
    return f"{ch}__{method}__x{scale}__{prep}__alpha-{alpha}" + ("__opaquefix" if fix else "") + ".png"


def worker(ch, method, scales, device, preps, alpha_modes):
    import psutil
    import torch
    from app.image_processing.upscale import SpandrelUpscaler, consistency, fringe, opaque_fix, upscale_rgba
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.05)
    threading.Thread(target=sampler, daemon=True).start()
    orig_p = find_original(ch)
    info = image_info(orig_p)
    rgba = load_rgba(orig_p)
    out_dir = char_dir(ch) / "upscale"
    out_dir.mkdir(exist_ok=True)
    model = None
    res = []
    if method in AI_MODELS:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = SpandrelUpscaler(models_dir() / "upscale" / AI_MODELS[method], device).load()
    for scale in scales:
        for prep in preps:
            for am in alpha_modes:
                if am == "model" and model is None:
                    continue
                t = time.perf_counter()
                up, meta = upscale_rgba(rgba, scale, method if model is None else "model", model, prep, am)
                total = time.perf_counter() - t
                p = out_dir / fname(ch, method, scale, prep, am)
                Image.fromarray(up, "RGBA").save(p, compress_level=6)
                meta.pop("method", None)
                r = {**meta, "character": ch, "method": method, "scale": scale, "rgb_prep": prep, "alpha_mode": am,
                     "device": (model.device if model else "cpu"), "file": rel(p), "bytes": p.stat().st_size,
                     "size": [up.shape[1], up.shape[0]], "process_s": round(total, 3),
                     "consistency": consistency(rgba, up), "fringe": fringe(rgba, up)}
                if model:
                    r["model_file"] = AI_MODELS[method]
                    r["arch"] = model.arch
                    r["load_s"] = round(model.timings["load_s"], 3)
                    r["tile"], r["overlap"], r["half"] = model.tile, model.overlap, model.half
                fixed = opaque_fix(up)
                pf = out_dir / fname(ch, method, scale, prep, am, True)
                Image.fromarray(fixed, "RGBA").save(pf, compress_level=6)
                r["opaquefix_file"] = rel(pf)
                res.append(r)
                print(json.dumps({k: r[k] for k in ("method", "scale", "rgb_prep", "alpha_mode", "process_s")}), flush=True)
    if model and model.device == "cuda":
        for r in res:
            r["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stop.set()
    for r in res:
        r["rss_peak_mib"] = round(peak[0] / 2**20, 1)
        r["original_sha256"] = info["sha256"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--methods", default="lanczos,bicubic")
    ap.add_argument("--scales", default="2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preps", default="bleed,naive")
    ap.add_argument("--alpha", default="lanczos")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out-json")
    a = ap.parse_args()
    scales = [int(s) for s in a.scales.split(",")]
    if a.worker:
        res = worker(a.character, a.methods, scales, a.device, a.preps.split(","), a.alpha.split(","))
        Path(a.out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        return
    out_dir = char_dir(a.character) / "upscale"
    out_dir.mkdir(exist_ok=True)
    rj = out_dir / "results.json"
    allres = json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else []
    for m in a.methods.split(","):
        tmp = out_dir / f"_tmp_{m}_{a.device}.json"
        t = time.perf_counter()
        r = subprocess.run([sys.executable, __file__, "--character", a.character, "--methods", m, "--scales", a.scales,
                            "--device", a.device, "--preps", a.preps, "--alpha", a.alpha, "--worker",
                            "--out-json", str(tmp)], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAILED", m, r.stderr[-1500:])
            continue
        new = json.loads(tmp.read_text(encoding="utf-8"))
        tmp.unlink()
        keys = {(x["method"], x["scale"], x["rgb_prep"], x["alpha_mode"], x["device"]) for x in new}
        allres = [x for x in allres if (x["method"], x["scale"], x["rgb_prep"], x["alpha_mode"], x["device"]) not in keys] + new
        print(f"{m}: {len(new)} outputs, wall {time.perf_counter() - t:.1f}s")
    rj.write_text(json.dumps(allres, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
