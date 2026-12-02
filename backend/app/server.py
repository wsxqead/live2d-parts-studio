"""Local PoC viewer backend. Binds to 127.0.0.1 only.

python -m app.server [--port 8765]   (run from backend/)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image

from app.config import PROJECT_ROOT, WORKSPACE, char_dir
from app.image_processing.original import find_original, image_info, load_rgba
from app.image_processing.parts import write_part
from app.image_processing.masks import restrict_to_alpha
from app.segmentation.backends import MODELS, create
from app.segmentation.base import Prompt, crop_for_box

VIEWER = PROJECT_ROOT / "tools" / "poc-viewer"
_lock = threading.Lock()
_state = {"seg": None, "key": None, "images": {}}


def _image(character):
    if character not in _state["images"]:
        p = find_original(character)
        rgba = load_rgba(p)
        a = rgba[..., 3:4].astype(np.float32) / 255
        rgb = np.clip(rgba[..., :3] * a + 255 * (1 - a), 0, 255).astype(np.uint8)
        _state["images"][character] = (p, image_info(p), rgba, rgb)
    return _state["images"][character]


def _segmenter(model, device):
    """Only ONE model resident at a time; switching unloads the previous one."""
    if _state["key"] != (model, device):
        if _state["seg"] is not None:
            _state["seg"].unload()
            _state["seg"] = None
        _state["seg"] = create(model, device).load()
        _state["key"] = (model, device)
    return _state["seg"]


def _png_b64(mask):
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


NAMES = {"hukseol": "흑설", "baekseol": "백설"}


def _label(cid, src):
    base = cid.split("_up")[0]
    name = NAMES.get(base, base)
    if not src:
        return f"{name} · 원본 해상도"
    tag = "선정 작업본" if cid.endswith("_sel") else "비교용"
    return f"{name} · {src['scale']}배 확대 ({tag})"


def api_characters(_):
    out = []
    for d in sorted(p for p in WORKSPACE.iterdir() if p.is_dir() and not p.name.startswith("_")):
        try:
            p = find_original(d.name)
        except FileNotFoundError:
            out.append({"id": d.name, "original": None})
            continue
        parts = [json.loads(j.read_text(encoding="utf-8")) for j in sorted((d / "parts").glob("*.json"))]
        bench = []
        sp = d / "benchmarks" / "summary.json"
        if sp.exists():
            bench = json.loads(sp.read_text(encoding="utf-8"))
        runs = sorted(x.name for x in (d / "benchmarks").iterdir() if x.is_dir()) if (d / "benchmarks").exists() else []
        prompts = json.loads((d / "prompts.json").read_text(encoding="utf-8")) if (d / "prompts.json").exists() else None
        src = json.loads((d / "SOURCE.json").read_text(encoding="utf-8")) if (d / "SOURCE.json").exists() else None
        sel = d / "restoration" / "selected.json"
        restoration = json.loads(sel.read_text(encoding="utf-8")) if sel.exists() else None
        out.append({"id": d.name, "label": _label(d.name, src), "original": f"workspace/{d.name}/original/{p.name}",
                    "info": image_info(p), "parts": parts, "benchmark": bench, "runs": runs, "prompts": prompts,
                    "source": src, "restoration": restoration})
    return {"characters": out, "models": MODELS}


def api_segment(body):
    ch = body["character"]
    _, info, rgba, rgb = _image(ch)
    prompt = Prompt.from_dict(body)
    with _lock:
        t0 = time.perf_counter()
        seg = _segmenter(body.get("model", "sam2.1_tiny"), body.get("device", "auto"))
        load_s = time.perf_counter() - t0
        crop = crop_for_box(prompt.box, rgb.shape, margin=0.6) if body.get("crop") and prompt.box else None
        embed_s = seg.set_image(rgb, info["sha256"], crop=crop)
        t = time.perf_counter()
        cands = seg.predict(prompt, multimask=True)
        pred_s = time.perf_counter() - t
        mem = None
        try:
            import torch
            if seg.device == "cuda":
                mem = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:
            pass
    return {"device": seg.device, "model": seg.name, "load_s": round(load_s, 3), "embed_s": round(embed_s, 3),
            "predict_s": round(pred_s, 4), "gpu_peak_mib": mem, "crop": crop,
            "candidates": [{"score": round(c.score, 4), "mask": _png_b64(restrict_to_alpha(c.mask, rgba[..., 3]))}
                           for c in cands]}


def api_save_part(body):
    ch = body["character"]
    p, info, rgba, _ = _image(ch)
    m = np.array(Image.open(io.BytesIO(base64.b64decode(body["mask"])))) > 0
    m = restrict_to_alpha(m, rgba[..., 3])
    out_dir = char_dir(ch) / "parts" / "manual"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = write_part(character=ch, part_id=body["part_id"], part_name=body.get("part_name", body["part_id"]),
                      original_rgba=rgba, original_info=info, raw_mask=m,
                      model={"name": body.get("model"), "device": body.get("device"), "via": "poc-viewer"},
                      prompt=body.get("prompt", {}), status="unreviewed", occluded=True, out_dir=out_dir)
    return {"saved": meta["files"]}


ROUTES = {"/api/segment": api_segment, "/api/save-part": api_save_part}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, data: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/characters":
            return self._json(api_characters(None))
        if path in ("/", "/index.html"):
            f = VIEWER / "index.html"
        elif path.startswith("/workspace/"):
            f = (PROJECT_ROOT / path.lstrip("/")).resolve()
            if WORKSPACE.resolve() not in f.parents:
                return self._send(403, b"forbidden", "text/plain")
        else:
            f = (VIEWER / path.lstrip("/")).resolve()
            if VIEWER.resolve() not in f.parents:
                return self._send(403, b"forbidden", "text/plain")
        if not f.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ROUTES:
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            self._json(ROUTES[path](body))
        except Exception as e:  # report to UI rather than crash
            import traceback
            self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"PoC viewer: http://127.0.0.1:{a.port}/  (localhost only, Ctrl+C to stop)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
