"""Run the official See-through layer-decomposition scripts under a resource guard.

The official repo (local.json "see_through_dir") is run unmodified as a subprocess.
Input is a COPY of workspace/<char>/original/001.png; outputs go to
workspace/<char>/seethrough/<run>/ (workspace lives on D: via junction).

    python scripts/run_seethrough.py --character hukseol --mode nf4 --resolution 768 --extra "--no_group_offload --resolution_depth 512"
    python scripts/run_seethrough.py --character hukseol --mode blockswap --resolution 1024

Guard (polled every second): the run is killed when available RAM < --min-ram-gb, a drive
(C: system / output drive / HF cache drive) drops below --min-disk-gb, or the timeout passes.
Records exit code, time, peak GPU memory (nvidia-smi, whole GPU) and peak process RSS in run.json.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import _local_config, models_dir, WORKSPACE  # noqa: E402

SCRIPTS = {"nf4": "inference/scripts/inference_psd_quantized.py",
           "bf16": "inference/scripts/inference_psd_quantized.py",
           "blockswap": "inference/scripts/inference_psd_blockswap.py"}


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def tree_rss(p):
    try:
        procs = [p] + p.children(recursive=True)
        return sum(c.memory_info().rss for c in procs if c.is_running())
    except psutil.Error:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="hukseol")
    ap.add_argument("--mode", choices=list(SCRIPTS), default="nf4")
    ap.add_argument("--resolution", type=int, default=768)
    ap.add_argument("--extra", default="", help="extra official CLI flags, space separated")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--min-ram-gb", type=float, default=2.0)
    ap.add_argument("--min-disk-gb", type=float, default=5.0)
    ap.add_argument("--timeout-min", type=float, default=60)
    ap.add_argument("--online", action="store_true", help="allow HF downloads (blockswap first run)")
    a = ap.parse_args()

    cfg = _local_config()
    repo = Path(cfg["see_through_dir"])
    hf_home = os.environ.get("HF_HOME") or cfg.get("hf_home") or str(Path(models_dir()).parent / "hf_cache")
    src = WORKSPACE / a.character / "original" / "001.png"
    run = a.run_name or f"{a.mode}_{a.resolution}"
    out = WORKSPACE / a.character / "seethrough" / run
    out.mkdir(parents=True, exist_ok=True)
    inp = out / f"{a.character}.png"
    shutil.copyfile(src, inp)  # never pass the original itself

    argv = [sys.executable, SCRIPTS[a.mode], "--srcp", str(inp), "--save_dir", str(out / "out"),
            "--save_to_psd", "--tblr_split", "--resolution", str(a.resolution)]
    if a.mode == "bf16":
        argv += ["--quant_mode", "none"]
    argv += [x for x in a.extra.split() if x]
    env = {**os.environ, "HF_HOME": hf_home, "PYTHONPATH": f"{repo / 'common'}{os.pathsep}{repo}",
           "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "PYTHONWARNINGS": "ignore", "PYTHONUNBUFFERED": "1"}
    if not a.online:
        env["HF_HUB_OFFLINE"] = "1"
    drives = {Path(os.environ.get("SystemDrive", "C:") + "\\"), Path(Path(out).resolve().anchor), Path(Path(hf_home).anchor)}

    base_gpu = gpu_used_mib()
    print(f"run={run} baseline_gpu_mib={base_gpu} avail_ram_gb={psutil.virtual_memory().available/2**30:.1f}", flush=True)
    print("args:", " ".join(argv[1:]), flush=True)
    t0 = time.time()
    with open(out / "stdout.txt", "w", encoding="utf-8") as so, open(out / "stderr.txt", "w", encoding="utf-8") as se:
        p = subprocess.Popen(argv, cwd=repo, env=env, stdout=so, stderr=se)
        pp = psutil.Process(p.pid)
        peak_gpu, peak_rss, min_ram, abort = base_gpu, 0, 1e9, None
        while p.poll() is None:
            g = gpu_used_mib(); peak_gpu = max(peak_gpu, g)
            peak_rss = max(peak_rss, tree_rss(pp))
            ram = psutil.virtual_memory().available / 2**30; min_ram = min(min_ram, ram)
            low = [str(d) for d in drives if shutil.disk_usage(d).free / 2**30 < a.min_disk_gb]
            if ram < a.min_ram_gb:
                abort = f"available RAM {ram:.1f} GB < {a.min_ram_gb}"
            elif low:
                abort = f"disk below {a.min_disk_gb} GB: {low}"
            elif time.time() - t0 > a.timeout_min * 60:
                abort = f"timeout {a.timeout_min} min"
            if abort:
                for c in pp.children(recursive=True):
                    c.kill()
                p.kill(); p.wait()
                break
            time.sleep(1)
    dt = time.time() - t0
    files = sorted(str(f.relative_to(out)).replace("\\", "/") for f in (out / "out").rglob("*") if f.is_file()) if (out / "out").exists() else []
    err_tail = (out / "stderr.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
    res = {"character": a.character, "mode": a.mode, "resolution": a.resolution, "extra": a.extra,
           "exit_code": p.returncode, "aborted": abort, "seconds": round(dt, 1),
           "gpu_baseline_mib": base_gpu, "gpu_peak_mib": peak_gpu, "gpu_peak_delta_mib": peak_gpu - base_gpu,
           "proc_peak_rss_gb": round(peak_rss / 2**30, 2), "min_available_ram_gb": round(min_ram, 2),
           "psd": [f for f in files if f.endswith(".psd")], "n_files": len(files),
           "stdout_tail": (out / "stdout.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:],
           "stderr_tail": err_tail}
    (out / "run.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("stdout_tail",)}, indent=1, ensure_ascii=False))
    sys.exit(0 if p.returncode == 0 and not abort else 1)


if __name__ == "__main__":
    main()
