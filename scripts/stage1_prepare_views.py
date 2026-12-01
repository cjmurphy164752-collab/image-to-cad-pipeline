#!/usr/bin/env python3
"""
Stage 1 — Multi-View Clay Conditioning & Gate 1 Epipolar Validator
==================================================================
Prepares 4 orthographic clay views (front, left, back, right) + optional hero
image for the local 3-engine AI-3D ensemble:
  1. Extracts clean foreground alpha masks via:
       - Existing PNG transparency (if already transparent), OR
       - Local BiRefNet ONNX matting (`--bg-mode birefnet` or `auto` when a local
         `birefnet_lite.onnx` / `birefnet_general.onnx` checkpoint is present —
         ideal for real-world photos on cluttered backdrops), OR
       - Border-connected pure-white studio flood-fill (`--bg-mode floodfill`).
  2. Computes normalized vertical extent & centroid alignment across views and
     hard-fails Gate 1 if cross-view height drift exceeds `--max-drift-pct`.
  3. Emits:
       - `pixal3d/`: 1024x1024 zero-halo premultiplied black-bg RGBA views
       - `hunyuan/`: 1024x1024 clean white-bg RGB studio views
       - `hero_white.png`: 1024x1024 1.2x-padded white-bg hero for Hi3D 1024^3
       - `gate1_report.json`: machine-readable optical consistency report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

_BIREFNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_BIREFNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ORT_SESSION_CACHE: Dict[str, Any] = {}


def resolve_birefnet_model(explicit_path: str = "") -> Optional[Path]:
    """Locate a local BiRefNet ONNX checkpoint from explicit path or AI3D_MODELS_DIR."""
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        return p if p.exists() else None
    roots = []
    if os.environ.get("AI3D_MODELS_DIR"):
        roots.append(Path(os.environ["AI3D_MODELS_DIR"]).expanduser())
    roots.append(Path("./models"))
    for root in roots:
        for fname in ("birefnet_lite.onnx", "birefnet_general.onnx"):
            cand = (root / "matting" / fname).resolve()
            if cand.exists():
                return cand
    return None


def _get_birefnet_session(onnx_path: Path) -> Any:
    key = str(onnx_path.resolve())
    if key in _ORT_SESSION_CACHE:
        return _ORT_SESSION_CACHE[key]
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "Local BiRefNet matting requires 'onnxruntime' (or 'onnxruntime-gpu'). "
            "Install with: pip install onnxruntime"
        ) from exc

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    sess = ort.InferenceSession(key, providers=providers or ["CPUExecutionProvider"])
    _ORT_SESSION_CACHE[key] = sess
    return sess


def extract_foreground_birefnet(
    img: Image.Image,
    onnx_path: Path,
    input_size: int = 1024,
    session: Any = None,
) -> Image.Image:
    """Run local BiRefNet ONNX background matting (1024x1024 ImageNet-normalized NCHW)."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size

    resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - _BIREFNET_MEAN) / _BIREFNET_STD
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    sess = session if session is not None else _get_birefnet_session(onnx_path)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: tensor})
    pred = np.asarray(outputs[-1], dtype=np.float32).squeeze()

    # Apply sigmoid if output contains raw logits outside [0, 1]
    if float(pred.min()) < -1e-3 or float(pred.max()) > 1.001:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -30.0, 30.0)))
    mask_u8 = np.clip(np.round(pred * 255.0), 0, 255).astype(np.uint8)
    mask_img = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    rgba = rgb.convert("RGBA")
    rgba.putalpha(mask_img)
    return rgba


def extract_foreground_rgba(
    img: Image.Image,
    white_thresh: int = 245,
    bg_mode: str = "auto",
    bg_model: Optional[Path] = None,
) -> Tuple[Image.Image, str]:
    """Return (RGBA image, backend_used) derived from alpha channel, local BiRefNet ONNX, or white flood-fill."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    if np.min(alpha) < 250:
        return rgba, "existing_alpha"

    if bg_mode == "birefnet":
        if bg_model is None or not bg_model.exists():
            raise FileNotFoundError(
                "BiRefNet ONNX model not found. Download it first with:\n"
                "  python scripts/download_models.py --engine matting --models-dir ./models"
            )
        return extract_foreground_birefnet(rgba, bg_model), f"birefnet:{bg_model.name}"

    if bg_mode == "auto" and bg_model is not None and bg_model.exists():
        return extract_foreground_birefnet(rgba, bg_model), f"birefnet:{bg_model.name}"

    # Matte white-background keying using border-connected flood fill (avoids punching white highlights)
    rgb = arr[:, :, :3].astype(np.int16)
    is_white = (rgb[:, :, 0] >= white_thresh) & (rgb[:, :, 1] >= white_thresh) & (rgb[:, :, 2] >= white_thresh)
    h, w = is_white.shape
    bg = np.zeros((h, w), dtype=bool)
    stack = []
    for x in range(w):
        if is_white[0, x]:
            bg[0, x] = True
            stack.append((0, x))
        if is_white[h - 1, x]:
            bg[h - 1, x] = True
            stack.append((h - 1, x))
    for y in range(h):
        if is_white[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            stack.append((y, 0))
        if is_white[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            stack.append((y, w - 1))

    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_white[ny, nx]:
                bg[ny, nx] = True
                stack.append((ny, nx))

    out = arr.copy()
    out[:, :, 3] = np.where(bg, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA"), "white_floodfill"


def bbox_metrics(rgba: Image.Image) -> Dict[str, float]:
    arr = np.array(rgba, dtype=np.uint8)
    mask = arr[:, :, 3] > 20
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("Empty foreground mask — verify input image is not completely blank.")
    h, w = mask.shape
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "width_px": x1 - x0 + 1,
        "height_px": y1 - y0 + 1,
        "height_ratio": (y1 - y0 + 1) / float(h),
        "width_ratio": (x1 - x0 + 1) / float(w),
        "center_y_ratio": (0.5 * (y0 + y1)) / float(h),
        "fill_ratio": float(mask.mean()),
    }


def pad_and_resize(
    rgba: Image.Image,
    target_size: int = 1024,
    fill_fraction: float = 0.84,
    premultiply_black: bool = False,
) -> Image.Image:
    """Crop tightly to foreground, center on square canvas at target_size, and optionally premultiply black bg."""
    m = bbox_metrics(rgba)
    crop = rgba.crop((m["x0"], m["y0"], m["x1"] + 1, m["y1"] + 1))
    cw, ch = crop.size
    scale = (target_size * fill_fraction) / max(cw, ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0) if premultiply_black else (255, 255, 255, 255))
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy), resized)

    if premultiply_black:
        arr = np.array(canvas, dtype=np.float32)
        a = arr[:, :, 3:4] / 255.0
        arr[:, :, :3] = arr[:, :, :3] * a
        # Eliminate residual dark-fringe halo pixels
        arr[arr[:, :, 3] < 8, :4] = 0.0
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    return canvas.convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1: Normalize multi-view clay renders & validate Gate 1 epipolar drift.")
    ap.add_argument("--front", required=True)
    ap.add_argument("--left", required=True)
    ap.add_argument("--back", required=True)
    ap.add_argument("--right", default="", help="Optional if --mirror-left-to-right is set.")
    ap.add_argument("--hero", default="", help="Optional 3/4 white-bg hero view for Hi3D 1024^3 refinement.")
    ap.add_argument("--mirror-left-to-right", action="store_true", help="Synthesize right view as exact mirror of left view.")
    ap.add_argument("--white-thresh", type=int, default=245, help="RGB threshold for pure-white background keying.")
    ap.add_argument(
        "--bg-mode",
        choices=["auto", "floodfill", "birefnet"],
        default="auto",
        help="Foreground extraction backend: 'birefnet' (local ONNX matting), 'floodfill' (pure-white studio), or 'auto'.",
    )
    ap.add_argument(
        "--bg-model",
        default="",
        help="Optional path to local BiRefNet ONNX model (e.g., models/matting/birefnet_lite.onnx).",
    )
    ap.add_argument("--max-drift-pct", type=float, default=1.5, help="Max allowed cross-view vertical height drift (%%).")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    pixal_dir = out_dir / "pixal3d"
    hy3d_dir = out_dir / "hunyuan"
    pixal_dir.mkdir(parents=True, exist_ok=True)
    hy3d_dir.mkdir(parents=True, exist_ok=True)

    bg_model_path = resolve_birefnet_model(args.bg_model) if args.bg_mode != "floodfill" else None

    raw_paths: Dict[str, Tuple[Path, bool]] = {
        "front": (Path(args.front), False),
        "left": (Path(args.left), False),
        "back": (Path(args.back), False),
    }
    if args.mirror_left_to_right:
        raw_paths["right"] = (Path(args.left), True)
    elif args.right:
        raw_paths["right"] = (Path(args.right), False)
    else:
        ap.error("Provide --right or pass --mirror-left-to-right.")

    metrics: Dict[str, Dict[str, float]] = {}
    backends_used: Dict[str, str] = {}
    for name, (src_path, flip_h) in raw_paths.items():
        img = Image.open(src_path)
        if flip_h:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgba, backend = extract_foreground_rgba(
            img,
            white_thresh=args.white_thresh,
            bg_mode=args.bg_mode,
            bg_model=bg_model_path,
        )
        backends_used[name] = backend
        metrics[name] = bbox_metrics(rgba)

        pixal_img = pad_and_resize(rgba, target_size=1024, fill_fraction=0.84, premultiply_black=True)
        pixal_img.save(pixal_dir / f"view_{name}.png")

        hy3d_img = pad_and_resize(rgba, target_size=1024, fill_fraction=0.84, premultiply_black=False)
        hy3d_img.save(hy3d_dir / f"view_{name}.png")

    if args.hero:
        hero_rgba, hero_backend = extract_foreground_rgba(
            Image.open(args.hero),
            white_thresh=args.white_thresh,
            bg_mode=args.bg_mode,
            bg_model=bg_model_path,
        )
        backends_used["hero"] = hero_backend
        # Hi3D performs best with ~1.2x padding (~80% object fill) on pure white background
        hero_white = pad_and_resize(hero_rgba, target_size=1024, fill_fraction=0.80, premultiply_black=False)
        hero_white.save(out_dir / "hero_white.png")

    # Gate 1 Epipolar Consistency Check (compare raw vertical height ratios across all 4 orthographic views)
    h_ratios = [metrics[k]["height_ratio"] for k in ("front", "left", "back", "right")]
    mean_h = float(np.mean(h_ratios))
    max_drift_pct = 100.0 * (max(h_ratios) - min(h_ratios)) / max(mean_h, 1e-6)
    passed = max_drift_pct <= args.max_drift_pct

    report = {
        "gate": "GATE_1_OPTICAL_CONSISTENCY",
        "status": "PASS" if passed else "FAIL",
        "bg_matting_backends": backends_used,
        "max_height_drift_pct": round(max_drift_pct, 3),
        "threshold_pct": args.max_drift_pct,
        "views": metrics,
    }
    report_path = out_dir / "gate1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[Gate 1] Cross-view height drift: {max_drift_pct:.2f}% (limit <= {args.max_drift_pct:.2f}%) -> {report['status']}")
    print(f"Prepared views saved to: {out_dir}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
