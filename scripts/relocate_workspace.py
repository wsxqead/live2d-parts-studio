"""Move <project>/workspace to another drive and leave a directory junction behind.

All existing paths ("workspace/<char>/...") and scripts keep working because the
project still sees <project>/workspace; only the bytes live on the target drive.

    python scripts/relocate_workspace.py --target D:/live2d-parts-studio-env/workspace            # dry run
    python scripts/relocate_workspace.py --target D:/live2d-parts-studio-env/workspace --apply    # copy + verify + junction
    python scripts/relocate_workspace.py --target ... --apply --delete-old                         # also remove the verified old copy

Steps (each verified before the next):
  1. copy every file to --target (refuses if the target already has files)
  2. compare size + SHA-256 of every file
  3. rename <project>/workspace -> workspace.__old_<time>
  4. create junction <project>/workspace -> target (Windows: mklink /J, no admin needed)
  5. re-hash every file through the junction
  6. (--delete-old) remove workspace.__old_<time>
The target path is recorded as "workspace_dir" in local.json (information only).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT / "workspace"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inventory(base: Path) -> dict:
    return {f.relative_to(base).as_posix(): (f.stat().st_size, sha(f)) for f in base.rglob("*") if f.is_file()}


def is_link(p: Path) -> bool:
    return p.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--delete-old", action="store_true")
    a = ap.parse_args()
    target = Path(a.target)
    if is_link(WS):
        print(f"workspace is already a link -> {os.path.realpath(WS)}"); return
    t0 = time.time()
    src = inventory(WS)
    resume = target.exists() and any(target.iterdir())
    if resume and inventory(target) != src:
        sys.exit(f"target {target} is not empty and differs from workspace; refusing")
    total = sum(s for s, _ in src.values())
    print(f"files={len(src)} bytes={total} ({total/2**30:.2f} GiB) free_on_target={shutil.disk_usage(target.anchor).free/2**30:.1f} GiB")
    if not a.apply:
        print("dry run; add --apply"); return

    if not resume:  # an identical, already-verified copy (earlier interrupted run) is reused
        shutil.copytree(WS, target, dirs_exist_ok=True)
    dst = inventory(target)
    bad = [k for k in src if dst.get(k) != src[k]]
    if bad or len(dst) != len(src):
        sys.exit(f"copy verification FAILED ({len(bad)} mismatches, src={len(src)} dst={len(dst)}); workspace untouched")
    print("copy verified")

    old = ROOT / f"workspace.__old_{time.strftime('%Y%m%d%H%M%S')}"
    WS.rename(old)
    try:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(WS), str(target)], check=True, capture_output=True)
        else:
            WS.symlink_to(target, target_is_directory=True)
        via = inventory(WS)
        if via != src:
            raise RuntimeError("verification through the junction failed")
    except Exception:
        if is_link(WS):
            os.rmdir(WS)  # removes only the junction, never the target contents
        old.rename(WS)
        raise
    print(f"junction {WS} -> {target} verified")

    cfg_p = ROOT / "local.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
    cfg["workspace_dir"] = target.as_posix()
    cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if a.delete_old:
        shutil.rmtree(old)
        print(f"removed verified old copy {old.name}")
    else:
        print(f"old copy kept at {old} (delete after checking)")
    print(json.dumps({"files": len(src), "bytes": total, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
