#!/usr/bin/env python3
"""
Fast 8-Stream In-Order Resumable Downloader for the Local AI-3D & Matting Stack
===============================================================================
Downloads public open-weight checkpoints from HuggingFace (no HF token needed):
  - Stage 1 Matting: BiRefNet Lite ONNX (224 MB) / BiRefNet General ONNX (973 MB)
  - Engine A: Pixal3D Multi-View (TRELLIS.2 O-Voxel 512^3 + 1536^3)
  - Engine B: Hi3D v1.0 (SPARC3D 1024^3 Mesh Refiner)
  - Engine C: Hunyuan3D-2mv Turbo (4-View DiT + ShapeVAE 384^3)

No HuggingFace token is required; all repositories are public.
Uses sequential in-order chunk appending to avoid slow sparse zero-fill on
exFAT/NTFS and eliminate HDD seek thrash while supporting instant resume.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

MODEL_MANIFEST: List[Dict[str, str]] = [
    # Stage 1 — Local Background Matting (MIT-licensed BiRefNet ONNX, CPU or CUDA)
    {
        "engine": "matting",
        "subdir": "matting",
        "filename": "birefnet_lite.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
    },
    {
        "engine": "matting_hq",
        "subdir": "matting",
        "filename": "birefnet_general.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet-ONNX/resolve/main/onnx/model.onnx",
    },
    # Engine A — Pixal3D Multi-View (TRELLIS.2 O-Voxel)
    {
        "engine": "pixal3d",
        "subdir": "diffusion_models",
        "filename": "pixal3d_multiview_int8_convrot.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors",
    },
    {
        "engine": "pixal3d",
        "subdir": "clip_vision",
        "filename": "dino_v3_L_naf_fp32.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors",
    },
    {
        "engine": "pixal3d",
        "subdir": "vae",
        "filename": "trellis_2_shape_vae_bf16.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors",
    },
    # Engine B — Hi3D v1.0 (SPARC3D High-Frequency Mesh Refiner)
    {
        "engine": "hi3d",
        "subdir": "checkpoints",
        "filename": "hi3d_v1_int8.safetensors",
        "url": "https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/checkpoints/hi3d_v1_int8.safetensors",
    },
    {
        "engine": "hi3d",
        "subdir": "clip_vision",
        "filename": "dinov2-large.safetensors",
        "url": "https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/clip_vision/dinov2-large.safetensors",
    },
    {
        "engine": "hi3d",
        "subdir": "clip_vision",
        "filename": "clip-vit-large-patch14.safetensors",
        "url": "https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/clip_vision/clip-vit-large-patch14.safetensors",
    },
    # Engine C — Hunyuan3D-2mv Turbo (Fast 4-View DiT Baseline)
    {
        "engine": "hunyuan",
        "subdir": "checkpoints",
        "filename": "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Hunyuan-3D-2.0/resolve/main/split_files/hunyuan3d-dit-v2-mv-turbo_fp16.safetensors",
    },
]


def get_remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "image-to-cad-pipeline/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def fetch_range(url: str, start: int, end: int) -> bytes:
    expected = end - start + 1
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "image-to-cad-pipeline/2.0", "Range": f"bytes={start}-{end}"},
            )
            bufs = []
            got = 0
            with urllib.request.urlopen(req, timeout=60) as resp:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    bufs.append(block)
                    got += len(block)
            if got == expected:
                return b"".join(bufs)
            raise IOError(f"Short read {got}/{expected} bytes")
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError("Unreachable retry state")


def download_one(url: str, out_path: Path, workers: int, chunk_mb: int, dry_run: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = get_remote_size(url)

    if out_path.exists() and out_path.stat().st_size == total:
        print(f"[SKIP] Already complete: {out_path} ({total / 1e9:.3f} GB)", flush=True)
        return

    if dry_run:
        print(f"[PLAN] Would download {out_path.name} ({total / 1e9:.3f} GB) -> {out_path}", flush=True)
        return

    tmp_path = out_path.with_suffix(out_path.suffix + ".stream")
    chunk_bytes = chunk_mb * 1024 * 1024
    chunks = []
    pos = 0
    while pos < total:
        end = min(pos + chunk_bytes - 1, total - 1)
        chunks.append((pos, end))
        pos = end + 1

    start_idx = 0
    if tmp_path.exists():
        cur = tmp_path.stat().st_size
        full_chunks = 0 if cur > total else cur // chunk_bytes
        aligned = full_chunks * chunk_bytes
        if aligned != cur:
            with open(tmp_path, "r+b") as f:
                f.truncate(aligned)
        start_idx = full_chunks

    base_written = start_idx * chunk_bytes
    written = base_written
    t0 = time.time()
    print(
        f"[DL]   {out_path.name} | {total / 1e9:.3f} GB | chunk {start_idx}/{len(chunks)} | {workers} streams",
        flush=True,
    )

    with open(tmp_path, "ab") as out_f, ThreadPoolExecutor(max_workers=workers) as ex:
        window = max(workers * 2, 12)
        in_flight = {}
        next_submit = start_idx
        next_write = start_idx

        while next_write < len(chunks):
            while next_submit < len(chunks) and len(in_flight) < window:
                s, e = chunks[next_submit]
                in_flight[next_submit] = ex.submit(fetch_range, url, s, e)
                next_submit += 1

            data = in_flight.pop(next_write).result()
            out_f.write(data)
            written += len(data)
            next_write += 1
            if next_write % 8 == 0 or next_write == len(chunks):
                out_f.flush()
                dt = max(time.time() - t0, 1e-3)
                rate = (written - base_written) / dt / 1e6
                print(
                    f"       [{next_write:3d}/{len(chunks)}] {written / 1e9:.3f}/{total / 1e9:.3f} GB "
                    f"({100.0 * written / total:5.1f}%) | {rate:5.1f} MB/s",
                    flush=True,
                )

    if tmp_path.stat().st_size != total:
        raise RuntimeError(f"Download size mismatch: {tmp_path.stat().st_size} != {total}")
    os.replace(tmp_path, out_path)
    print(f"[OK]   Saved {out_path} ({total / 1e9:.3f} GB) in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download open-weight AI-3D models into a ComfyUI models directory.")
    ap.add_argument(
        "--models-dir",
        default=os.environ.get("AI3D_MODELS_DIR", "./models"),
        help="Path to ComfyUI/models directory (or set AI3D_MODELS_DIR env var).",
    )
    ap.add_argument(
        "--engine",
        choices=["all", "matting", "matting_hq", "pixal3d", "hi3d", "hunyuan"],
        default="all",
        help="Select which local model weights to download ('all' fetches 3 AI-3D engines + BiRefNet Lite matting).",
    )
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP range workers.")
    ap.add_argument("--chunk-mb", type=int, default=16, help="Chunk size in MiB.")
    ap.add_argument("--dry-run", action="store_true", help="Print sizes and destinations without downloading.")
    args = ap.parse_args()

    models_root = Path(args.models_dir).resolve()
    if args.engine == "all":
        items = [m for m in MODEL_MANIFEST if m["engine"] != "matting_hq"]
    else:
        items = [m for m in MODEL_MANIFEST if m["engine"] == args.engine]
    print(f"Target models directory: {models_root} ({len(items)} checkpoints)")

    for item in items:
        dest = models_root / item["subdir"] / item["filename"]
        download_one(item["url"], dest, workers=args.workers, chunk_mb=args.chunk_mb, dry_run=args.dry_run)

    print("All requested checkpoints verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
