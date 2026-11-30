#!/usr/bin/env python3
"""
Stage 2 — Local GPU 3-Engine AI-3D Ensemble Orchestrator (Headless ComfyUI)
===========================================================================
Connects to a local ComfyUI server (default http://127.0.0.1:8188), uploads
Stage 1 prepared multi-view images, executes up to 3 open-weight 3D engines
sequentially with explicit VRAM cleanup (`POST /free`) between models, and
saves all generated `.glb` candidates plus an immutable `run_manifest.json`:

  1. Pixal3D Multi-View (TRELLIS.2 O-Voxel 512^3 + 1536^3)
  2. Hunyuan3D-2mv Turbo (Fast 4-View DiT + ShapeVAE 384^3)
  3. Hi3D v1.0 (SPARC3D 1024^3 Mesh Refiner conditioned on base mesh + hero)
"""
from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List


def assert_local_url(url: str, allow_remote: bool) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing non-loopback ComfyUI host '{host}' by default. "
            "Pass --allow-remote only if targeting a trusted private LAN GPU."
        )


def http_json(url: str, payload: Dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw) if raw else {}


def upload_file(base_url: str, local_path: Path, subfolder: str = "") -> str:
    boundary = f"----Img2CadBoundary{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="image"; filename="{local_path.name}"\r\n'.encode(),
        f"Content-Type: {mime}\r\n\r\n".encode(),
        local_path.read_bytes(),
        b"\r\n",
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
    ]
    if subfolder:
        parts.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="subfolder"\r\n\r\n{subfolder}\r\n'.encode(),
        ])
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{base_url}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read())
    name = res["name"]
    sub = res.get("subfolder", "")
    return f"{sub}/{name}" if sub else name


def flush_vram(base_url: str) -> None:
    try:
        http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True})
        time.sleep(2.0)
    except Exception:
        pass


def submit_and_wait(base_url: str, workflow: Dict[str, Any], poll_s: float = 2.0, timeout_s: int = 1800) -> Dict[str, Any]:
    client_id = uuid.uuid4().hex
    res = http_json(f"{base_url}/prompt", {"prompt": workflow, "client_id": client_id})
    prompt_id = res["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        hist = http_json(f"{base_url}/history/{prompt_id}")
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)[:500]}")
            return entry
        time.sleep(poll_s)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_s}s")


def collect_glb_outputs(base_url: str, history_entry: Dict[str, Any], out_dir: Path) -> List[Path]:
    saved: List[Path] = []
    outputs = history_entry.get("outputs", {})
    for _node_id, node_out in outputs.items():
        for key in ("result", "3d", "meshes", "files", "images"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, str) and item.lower().endswith(".glb"):
                    fname, sub = Path(item).name, str(Path(item).parent).replace("\\", "/")
                    sub = "" if sub == "." else sub
                elif isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(".glb"):
                    fname, sub = item["filename"], item.get("subfolder", "")
                else:
                    continue
                qs = urllib.parse.urlencode({"filename": fname, "subfolder": sub, "type": "output"})
                dest = out_dir / fname
                with urllib.request.urlopen(f"{base_url}/view?{qs}", timeout=120) as r:
                    dest.write_bytes(r.read())
                saved.append(dest)
    return saved


def patch_workflow(template: Dict[str, Any], replacements: Dict[str, Any], seed: int) -> Dict[str, Any]:
    wf = copy.deepcopy(template)
    for node in wf.values():
        inputs = node.get("inputs", {})
        if "seed" in inputs:
            inputs["seed"] = seed
        for k, v in list(inputs.items()):
            if isinstance(v, str) and v in replacements:
                inputs[k] = replacements[v]
            elif isinstance(v, dict):
                for dk, dv in list(v.items()):
                    if isinstance(dv, str) and dv in replacements:
                        v[dk] = replacements[dv]
    return wf


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2: Run the local 3-engine AI-3D ensemble via headless ComfyUI.")
    ap.add_argument("--views-dir", required=True, help="Output directory produced by stage1_prepare_views.py")
    ap.add_argument("--out-dir", required=True, help="Output directory for candidate .glb meshes and run_manifest.json")
    ap.add_argument("--workflows-dir", default="./workflows", help="Directory containing wf_*.json templates")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188", help="Local ComfyUI API endpoint")
    ap.add_argument("--allow-remote", action="store_true", help="Allow non-localhost ComfyUI URL")
    ap.add_argument("--engines", nargs="+", default=["pixal3d", "hunyuan", "hi3d"], choices=["pixal3d", "hunyuan", "hi3d"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base_url = args.comfy_url.rstrip("/")
    assert_local_url(base_url, args.allow_remote)

    views_dir = Path(args.views_dir).resolve()
    wf_dir = Path(args.workflows_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "seed": args.seed,
        "engines": args.engines,
        "outputs": {},
        "timings_sec": {},
    }
    base_mesh_for_hi3d: Path | None = None

    if "pixal3d" in args.engines:
        print("[Engine A] Running Pixal3D Multi-View (512^3 + 1536^3)...", flush=True)
        flush_vram(base_url)
        reps = {
            f"VIEW_{v.upper()}.png": upload_file(base_url, views_dir / "pixal3d" / f"view_{v}.png")
            for v in ("front", "left", "back", "right")
        }
        wf = patch_workflow(json.loads((wf_dir / "wf_pixal3d_mv_1536.json").read_text()), reps, args.seed)
        t0 = time.time()
        hist = submit_and_wait(base_url, wf)
        glbs = collect_glb_outputs(base_url, hist, out_dir)
        manifest["timings_sec"]["pixal3d"] = round(time.time() - t0, 2)
        manifest["outputs"]["pixal3d"] = [str(p.name) for p in glbs]
        if glbs:
            base_mesh_for_hi3d = glbs[-1]
        print(f"  -> Saved {[p.name for p in glbs]} in {manifest['timings_sec']['pixal3d']}s", flush=True)

    if "hunyuan" in args.engines:
        print("[Engine C] Running Hunyuan3D-2mv Turbo (384^3)...", flush=True)
        flush_vram(base_url)
        reps = {
            f"VIEW_{v.upper()}.png": upload_file(base_url, views_dir / "hunyuan" / f"view_{v}.png")
            for v in ("front", "left", "back", "right")
        }
        wf = patch_workflow(json.loads((wf_dir / "wf_hunyuan3d_2mv.json").read_text()), reps, args.seed)
        t0 = time.time()
        hist = submit_and_wait(base_url, wf)
        glbs = collect_glb_outputs(base_url, hist, out_dir)
        manifest["timings_sec"]["hunyuan"] = round(time.time() - t0, 2)
        manifest["outputs"]["hunyuan"] = [str(p.name) for p in glbs]
        if base_mesh_for_hi3d is None and glbs:
            base_mesh_for_hi3d = glbs[-1]
        print(f"  -> Saved {[p.name for p in glbs]} in {manifest['timings_sec']['hunyuan']}s", flush=True)

    if "hi3d" in args.engines:
        hero_path = views_dir / "hero_white.png"
        if not hero_path.exists():
            raise FileNotFoundError(f"Hi3D requires {hero_path}; run stage1_prepare_views.py with --hero.")
        if base_mesh_for_hi3d is None:
            raise RuntimeError("Hi3D requires a base mesh from Pixal3D or Hunyuan3D.")
        print(f"[Engine B] Running Hi3D v1.0 SPARC3D 1024^3 refiner on {base_mesh_for_hi3d.name}...", flush=True)
        flush_vram(base_url)
        hero_ref = upload_file(base_url, hero_path)
        mesh_ref = upload_file(base_url, base_mesh_for_hi3d, subfolder="3d")
        reps = {"HERO_WHITE.png": hero_ref, "3d/BASE_MESH.glb": mesh_ref}
        wf = patch_workflow(json.loads((wf_dir / "wf_hi3d_refine.json").read_text()), reps, args.seed)
        t0 = time.time()
        hist = submit_and_wait(base_url, wf)
        glbs = collect_glb_outputs(base_url, hist, out_dir)
        manifest["timings_sec"]["hi3d"] = round(time.time() - t0, 2)
        manifest["outputs"]["hi3d"] = [str(p.name) for p in glbs]
        print(f"  -> Saved {[p.name for p in glbs]} in {manifest['timings_sec']['hi3d']}s", flush=True)

    flush_vram(base_url)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Run manifest written to {out_dir / 'run_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
