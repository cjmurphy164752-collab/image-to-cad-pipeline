#!/usr/bin/env python3
"""
Stage 1 — Multi-View Clay Conditioning & Gate 1 Epipolar Validator
==================================================================
Prepares 4 orthographic clay views (front, left, back, right) + optional hero
image for the local 3-engine AI-3D ensemble:
  1. Extracts clean foreground alpha masks from pure-white studio backdrops
     (or respects existing PNG transparency).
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
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image


def extract_foreground_rgba(img: Image.Image, white_thresh: int = 245) -> Image.Image:
    """Return RGBA image with clean alpha mask derived from alpha channel or white background."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    if np.min(alpha) < 250:
        # Respect existing transparency
        return rgba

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
    return Image.fromarray(out, mode="RGBA")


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
    ap.add_argument("--max-drift-pct", type=float, default=1.5, help="Max allowed cross-view vertical height drift (%%).")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    pixal_dir = out_dir / "pixal3d"
    hy3d_dir = out_dir / "hunyuan"
    pixal_dir.mkdir(parents=True, exist_ok=True)
    hy3d_dir.mkdir(parents=True, exist_ok=True)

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
    for name, (src_path, flip_h) in raw_paths.items():
        img = Image.open(src_path)
        if flip_h:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgba = extract_foreground_rgba(img, white_thresh=args.white_thresh)
        metrics[name] = bbox_metrics(rgba)

        pixal_img = pad_and_resize(rgba, target_size=1024, fill_fraction=0.84, premultiply_black=True)
        pixal_img.save(pixal_dir / f"view_{name}.png")

        hy3d_img = pad_and_resize(rgba, target_size=1024, fill_fraction=0.84, premultiply_black=False)
        hy3d_img.save(hy3d_dir / f"view_{name}.png")

    if args.hero:
        hero_rgba = extract_foreground_rgba(Image.open(args.hero), white_thresh=args.white_thresh)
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
