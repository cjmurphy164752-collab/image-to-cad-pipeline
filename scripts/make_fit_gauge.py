#!/usr/bin/env python3
"""
Physical Tolerance Calibration Coupon Generator (`print_fit_gauge.stl`)
=======================================================================
Generates a fast (~12-minute) physical calibration coupon directly from any
`SPEC.yaml` so you can verify exact press/slip fits for your filament & printer
BEFORE committing to a multi-hour production print:
  - 3 precision test pegs at (-0.05 mm, 0.00 mm, +0.05 mm) around nominal pin diameter
  - 3 precision test bores at (0.00 mm, +0.10 mm, +0.20 mm) around nominal bolt/thru diameter
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import manifold3d as m3d
import numpy as np
import trimesh
import yaml


def build_fit_gauge(pin_diam_mm: float, hole_diam_mm: float) -> trimesh.Trimesh:
    base_w, base_d, base_h = 72.0, 32.0, 6.0
    base = m3d.Manifold.cube([base_w, base_d, base_h], center=True).translate([0.0, 0.0, base_h * 0.5])

    # 3 test pegs along +Y half
    for i, delta in enumerate((-0.05, 0.0, 0.05)):
        r = max(0.5 * (pin_diam_mm + delta), 1.0)
        x = (i - 1) * 20.0
        peg = m3d.Manifold.cylinder(14.0, r, r, 128).translate([x, 7.5, base_h - 1.0])
        base = base + peg

    # 3 test holes along -Y half
    for i, delta in enumerate((0.0, 0.10, 0.20)):
        r = max(0.5 * (hole_diam_mm + delta), 0.8)
        x = (i - 1) * 20.0
        hole = m3d.Manifold.cylinder(base_h + 4.0, r, r, 128).translate([x, -7.5, -2.0])
        base = base - hole

    out = base.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(out.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(out.tri_verts, dtype=np.int64),
        process=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a 12-minute physical fit calibration coupon from SPEC.yaml.")
    ap.add_argument("--spec", required=True, help="Path to SPEC.yaml")
    ap.add_argument("--output", default="print_fit_gauge.stl", help="Output .stl path")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    hw = spec.get("hardware", {})
    pins = hw.get("precision_pins") or []
    pin_d = float(pins[0]["diameter_mm"]) if pins else 6.0
    hole_d = float(hw.get("mounting_plate", {}).get("bolt_pattern", {}).get("thru_diameter_mm", 4.5))

    mesh = build_fit_gauge(pin_diam_mm=pin_d, hole_diam_mm=hole_d)
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out)
    print(
        f"[Fit Gauge] Saved {out} | nominal pin={pin_d:.2f} mm (-0.05/0/+0.05) | "
        f"nominal hole={hole_d:.2f} mm (0/+0.10/+0.20) | watertight={mesh.is_watertight}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
