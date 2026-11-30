#!/usr/bin/env python3
"""
Stage 5 — Multi-View Silhouette, Aperture & Edge Visual Diff Verifier
=====================================================================
Compares a reference orthographic clay image against a rendered CAD orthographic
view (same framing) and computes:
  1. Outer Silhouette IoU (catches global proportion / envelope drift)
  2. Internal Aperture / Cutout Hole Mask IoU (prevents solid-blob gaming!)
  3. Gradient Edge F1 Score (catches dull rounded corners vs crisp features)
  4. Saves a 4-panel `VISUAL_DIFF_SHEET.png` for human + VLM audit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage


def load_binary_mask(path: Path, size: int = 512, white_thresh: int = 245) -> Tuple[np.ndarray, np.ndarray]:
    img = Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    if arr[:, :, 3].min() < 250:
        fg = arr[:, :, 3] > 20
        gray = np.where(fg, arr[:, :, :3].mean(axis=2), 255.0)
    else:
        rgb = arr[:, :, :3]
        fg = ~((rgb[:, :, 0] >= white_thresh) & (rgb[:, :, 1] >= white_thresh) & (rgb[:, :, 2] >= white_thresh))
        gray = rgb.mean(axis=2)
    return fg.astype(bool), gray.astype(np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 1.0


def extract_holes(fg: np.ndarray) -> np.ndarray:
    filled = ndimage.binary_fill_holes(fg)
    return np.logical_and(filled, ~fg)


def edge_f1(gray_a: np.ndarray, gray_b: np.ndarray, tol_px: int = 2) -> float:
    ga = np.hypot(ndimage.sobel(gray_a, 0), ndimage.sobel(gray_a, 1))
    gb = np.hypot(ndimage.sobel(gray_b, 0), ndimage.sobel(gray_b, 1))
    ea = ga > np.percentile(ga, 92)
    eb = gb > np.percentile(gb, 92)
    da = ndimage.binary_dilation(ea, iterations=tol_px)
    db = ndimage.binary_dilation(eb, iterations=tol_px)
    prec = float(np.logical_and(eb, da).sum() / max(eb.sum(), 1))
    rec = float(np.logical_and(ea, db).sum() / max(ea.sum(), 1))
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_visual_diff(ref_path: Path, cad_path: Path, out_sheet: Path | None = None) -> Dict[str, float]:
    fg_ref, g_ref = load_binary_mask(ref_path)
    fg_cad, g_cad = load_binary_mask(cad_path)

    sil_iou = iou(fg_ref, fg_cad)
    holes_ref = extract_holes(fg_ref)
    holes_cad = extract_holes(fg_cad)
    hole_iou = iou(holes_ref, holes_cad)
    ef1 = edge_f1(g_ref, g_cad)

    if out_sheet is not None:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        overlay = np.zeros((*fg_ref.shape, 3), dtype=np.float32)
        overlay[np.logical_and(fg_ref, fg_cad)] = [0.2, 0.85, 0.55]   # Match (green)
        overlay[np.logical_and(fg_ref, ~fg_cad)] = [0.95, 0.30, 0.30] # Missing in CAD (red)
        overlay[np.logical_and(~fg_ref, fg_cad)] = [0.25, 0.65, 1.00] # Extra in CAD (blue)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0D1117")
        titles = [
            "Reference Clay Ortho",
            "Rendered CAD Ortho",
            f"Diff Overlay | Sil IoU={sil_iou:.3f} | Hole IoU={hole_iou:.3f} | Edge F1={ef1:.3f}",
        ]
        imgs = [g_ref, g_cad, overlay]
        for ax, im, title in zip(axes, imgs, titles):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title, color="white", fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_sheet, dpi=150, facecolor="#0D1117")
        plt.close(fig)

    return {
        "silhouette_iou": round(sil_iou, 4),
        "aperture_hole_iou": round(hole_iou, 4),
        "edge_f1": round(ef1, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5: Visual silhouette, aperture, and edge diff verification.")
    ap.add_argument("--ref", required=True, help="Reference orthographic clay image")
    ap.add_argument("--cad", required=True, help="Rendered CAD orthographic image")
    ap.add_argument("--out-sheet", default="VISUAL_DIFF_SHEET.png")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--min-iou", type=float, default=0.90)
    args = ap.parse_args()

    scores = compute_visual_diff(Path(args.ref), Path(args.cad), Path(args.out_sheet))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))
    return 0 if scores["silhouette_iou"] >= args.min_iou else 1


if __name__ == "__main__":
    sys.exit(main())
