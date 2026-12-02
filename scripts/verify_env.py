"""Phase 0: verify the PyTorch execution environment (CUDA + CPU + fallback).

Usage: python scripts/verify_env.py [--out docs/env-result.json]
Writes a JSON report; never changes system settings.
"""
import argparse
import json
import platform
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    r = {"python": sys.version, "executable_rel": "venv python", "platform": platform.platform()}
    t0 = time.perf_counter()
    import torch
    r["torch_import_s"] = round(time.perf_counter() - t0, 3)
    r["torch_version"] = torch.__version__
    r["torch_cuda_build"] = torch.version.cuda
    r["cuda_available"] = torch.cuda.is_available()

    # CPU tensor test
    a = torch.randn(2048, 2048)
    t0 = time.perf_counter()
    for _ in range(5):
        c = a @ a
    r["cpu_matmul_2048x5_s"] = round(time.perf_counter() - t0, 3)
    r["cpu_threads"] = torch.get_num_threads()

    if r["cuda_available"]:
        r["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        r["gpu_total_mem_mib"] = props.total_memory // 2**20
        r["gpu_capability"] = f"{props.major}.{props.minor}"
        free, total = torch.cuda.mem_get_info()
        r["gpu_free_mib_before"] = free // 2**20
        torch.cuda.reset_peak_memory_stats()
        g = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            h = g @ g
        torch.cuda.synchronize()
        r["gpu_matmul_4096x10_s"] = round(time.perf_counter() - t0, 3)
        # numerical cross-check against CPU
        x = torch.randn(256, 256)
        r["gpu_cpu_max_abs_diff"] = float((x.cuda() @ x.cuda()).cpu().sub(x @ x).abs().max())
        r["gpu_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        del g, h
        torch.cuda.empty_cache()
        r["gpu_free_mib_after_cleanup"] = torch.cuda.mem_get_info()[0] // 2**20

    # fallback logic used by the app
    sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "backend")
    from app.utils.device import resolve_device
    r["resolve_auto"] = resolve_device("auto")
    r["resolve_cpu"] = resolve_device("cpu")
    r["resolve_cuda"] = resolve_device("cuda")

    print(json.dumps(r, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
