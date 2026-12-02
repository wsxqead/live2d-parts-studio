"""Path configuration. No absolute paths are hard-coded.

Resolution order for the model directory:
  1. env L2D_MODELS_DIR
  2. "models_dir" in <project>/local.json   (git-ignored, per machine)
  3. <project>/models
"""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT_ROOT / "workspace"


def _local_config() -> dict:
    p = PROJECT_ROOT / "local.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def models_dir() -> Path:
    v = os.environ.get("L2D_MODELS_DIR") or _local_config().get("models_dir")
    p = Path(v) if v else PROJECT_ROOT / "models"
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def char_dir(character: str) -> Path:
    return WORKSPACE / character


def rel(p: Path) -> str:
    """Project-relative POSIX path for metadata (portable between PCs).

    `workspace/` may be a directory junction / symlink to another drive
    (scripts/relocate_workspace.py), so the lexical path is tried before the
    resolved one and a resolved path inside the real workspace maps back to
    "workspace/...".
    """
    p = Path(p)
    candidates = [Path(os.path.abspath(p)), p.resolve()]
    for c in candidates:
        try:
            return c.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            pass
    try:
        return ("workspace" / p.resolve().relative_to(WORKSPACE.resolve())).as_posix()
    except ValueError:
        return p.name
