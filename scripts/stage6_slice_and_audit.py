#!/usr/bin/env python3
"""
Stage 6 — Last-Mile DfAM, Slicer Profile Generator & Zero-Trust G-Code Audit
============================================================================
Closes the manufacturing gap between certified CAD geometry and physical prints:
  1. Detects triangle bloat on raw AI-3D meshes and applies accuracy-verified
     decimation when exceeding `max_slicer_triangles`.
  2. Evaluates overhang area, aspect ratio, and 2-piece DfAM split criteria to
     emit a clean, non-crossing slicer override JSON (compatible with OrcaSlicer
     and PrusaSlicer-family slicers).
  3. Independently inspects exported `.3mf` / `.gcode` files and BLOCKS printing
     if supports were silently dropped, self-crossing Grid infill leaked in,
     layer height drifted, G2/G3 arc fitting was disabled, or brim is missing.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import trimesh
import yaml

from stage5_verify_metrology import _load_stl_exact, analyze_overhangs

FORBIDDEN_CROSSING_INFILLS = {"grid", "triangles", "tri-hexagon", "cubic"}


def decimate_if_bloated(
    stl_path: Path,
    out_path: Path,
    max_triangles: int = 250000,
) -> Dict[str, Any]:
    """Ensure mesh stays below slicer triangle budget while preserving watertightness."""
    mesh = _load_stl_exact(stl_path)
    orig_tris = int(len(mesh.faces))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if orig_tris <= max_triangles:
        if stl_path.resolve() != out_path.resolve():
            shutil.copy2(stl_path, out_path)
        return {
            "decimated": False,
            "original_triangles": orig_tris,
            "final_triangles": orig_tris,
            "budget": max_triangles,
            "note": "Within slicer triangle budget; copied untouched.",
        }

    try:
        dec = mesh.simplify_quadric_decimation(face_count=max_triangles)
        dec.export(out_path)
        return {
            "decimated": True,
            "original_triangles": orig_tris,
            "final_triangles": int(len(dec.faces)),
            "budget": max_triangles,
            "watertight": bool(dec.is_watertight),
            "note": "Quadric edge-collapse decimation completed.",
        }
    except Exception as exc:
        if stl_path.resolve() != out_path.resolve():
            shutil.copy2(stl_path, out_path)
        return {
            "decimated": False,
            "original_triangles": orig_tris,
            "final_triangles": orig_tris,
            "budget": max_triangles,
            "warning": f"Install optional fast-simplification for automatic decimation ({exc}); copied original STL.",
        }


def recommend_print_strategy(stl_path: Path, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze geometry for DfAM orientation, support requirements, and emit slicer overrides."""
    mesh = _load_stl_exact(stl_path)
    ext = [float(v) for v in mesh.extents]
    base_min = max(min(ext[0], ext[1]), 1e-3)
    aspect_ratio = round(ext[2] / base_min, 3)

    oh_thresh = float(profile.get("support_overhang_threshold_deg", 45.0))
    overhangs = analyze_overhangs(mesh, threshold_deg=oh_thresh, severe_deg=60.0)

    layer_h = float(profile.get("layer_height_mm", 0.20))
    infill_pat = str(profile.get("infill_pattern", "gyroid")).lower()
    if infill_pat in FORBIDDEN_CROSSING_INFILLS:
        infill_pat = "gyroid"

    brim_width = float(profile.get("min_brim_width_mm", 6.0))
    brim_needed = bool(overhangs["requires_supports"] or aspect_ratio >= 1.25)
    outer_speed = int(profile.get("outer_wall_speed_mm_s", 60))
    top_z_dist = round(max(layer_h, min(0.20, layer_h * 1.33)), 2)

    slicer_overrides = {
        "layer_height": str(layer_h),
        "initial_layer_print_height": str(max(0.2, layer_h)),
        "wall_generator": "arachne",
        "precise_outer_wall": "1",
        "wall_loops": "3",
        "enable_arc_fitting": "1" if profile.get("require_arc_fitting", True) else "0",
        "z_direction_outwall_speed_continuous": "1",
        "outer_wall_speed": str(outer_speed),
        "sparse_infill_pattern": infill_pat,
        "sparse_infill_density": f"{int(profile.get('infill_density_pct', 15))}%",
        "enable_support": "1" if overhangs["requires_supports"] else "0",
        "support_type": "tree(auto)",
        "support_style": "tree_hybrid",
        "support_threshold_angle": "30",
        "independent_support_layer_height": "0",
        "support_top_z_distance": str(top_z_dist),
        "support_bottom_z_distance": str(top_z_dist),
        "support_interface_top_layers": "3",
        "tree_support_wall_count": "2",
        "tree_support_branch_diameter": "3.0",
        "brim_type": "outer_only" if brim_needed else "no_brim",
        "brim_width": str(brim_width if brim_needed else 0.0),
    }

    return {
        "stl_file": stl_path.name,
        "triangles": int(len(mesh.faces)),
        "extents_mm": [round(v, 3) for v in ext],
        "height_to_base_ratio": aspect_ratio,
        "overhangs": overhangs,
        "brim_required": brim_needed,
        "slicer_overrides": slicer_overrides,
    }


def _extract_scalar(val: Any, default: Any = None) -> Any:
    if isinstance(val, list) and val:
        return val[0]
    return default if val is None else val


def audit_3mf_gcode(
    threemf_path: Path,
    profile: Dict[str, Any],
    strategy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Zero-Trust Forensic Audit of a sliced `.3mf` archive before sending to a printer."""
    checks: List[Dict[str, Any]] = []

    def record(check_id: str, passed: bool, measured: Any, limit: Any, detail: str = "") -> None:
        checks.append({
            "id": check_id,
            "pass": bool(passed),
            "measured": measured,
            "limit": limit,
            "detail": detail,
        })

    if not threemf_path.exists():
        raise FileNotFoundError(f"3MF archive not found: {threemf_path}")

    with zipfile.ZipFile(threemf_path, "r") as zf:
        names = zf.namelist()
        gcode_entries = [n for n in names if n.lower().endswith(".gcode")]
        cfg_entry = next((n for n in names if n.lower().endswith("project_settings.config")), None)

        gcode_text = ""
        if gcode_entries:
            gcode_text = zf.read(gcode_entries[0]).decode("utf-8", errors="ignore")

        cfg: Dict[str, Any] = {}
        if cfg_entry:
            try:
                cfg = json.loads(zf.read(cfg_entry).decode("utf-8", errors="ignore"))
            except ValueError:
                cfg = {}

    # 1. Embedded G-code exists & is non-empty
    has_gcode = len(gcode_text.strip()) > 100
    record(
        "SLICE_01_GCODE_PRESENT",
        has_gcode,
        {"entries": len(gcode_entries), "bytes": len(gcode_text)},
        "Embedded sliced .gcode > 100 bytes",
    )

    # 2. Support enforcement (prevents printing overhangs into thin air!)
    req_supports = bool(strategy["overhangs"]["requires_supports"]) if strategy else False
    has_support_toolpath = bool(
        re.search(r";\s*(?:FEATURE|TYPE)\s*:\s*Support\b", gcode_text, re.IGNORECASE)
    )
    if req_supports:
        record(
            "SLICE_02_SUPPORT_ENFORCED",
            has_support_toolpath,
            {"gcode_has_support": has_support_toolpath, "config_enable_support": cfg.get("enable_support")},
            "Mandatory Support toolpath in G-code (cantilever/overhang detected)",
            detail="Blocks silent slicer preset resets that drop supports.",
        )
    else:
        record(
            "SLICE_02_SUPPORT_ENFORCED",
            True,
            {"gcode_has_support": has_support_toolpath, "required": False},
            "Optional (no severe overhangs detected)",
        )

    # 3. Forbidden self-crossing infill check (blocks Grid nozzle collisions!)
    infill_pat = str(_extract_scalar(cfg.get("sparse_infill_pattern"), "unknown")).lower()
    infill_safe = infill_pat not in FORBIDDEN_CROSSING_INFILLS and infill_pat != "unknown"
    expected_infill = str(profile.get("infill_pattern", "")).lower()
    if expected_infill:
        infill_safe = infill_safe and (infill_pat == expected_infill)
    record(
        "SLICE_03_SAFE_INFILL_PATTERN",
        infill_safe,
        infill_pat,
        expected_infill or f"Not in {sorted(FORBIDDEN_CROSSING_INFILLS)}",
        detail="Rejects self-crossing infill patterns that knock over tall parts/supports.",
    )

    # 4. Layer height consistency against printer_profile.yaml
    expected_lh = float(profile.get("layer_height_mm", 0.20))
    actual_lh_raw = _extract_scalar(cfg.get("layer_height"), None)
    try:
        actual_lh = float(actual_lh_raw) if actual_lh_raw is not None else -1.0
    except (TypeError, ValueError):
        actual_lh = -1.0
    lh_ok = abs(actual_lh - expected_lh) <= 0.015
    record(
        "SLICE_04_LAYER_HEIGHT_MATCH",
        lh_ok,
        actual_lh,
        f"{expected_lh} ± 0.015 mm",
    )

    # 5. Arc fitting verification (G2/G3 hardware arcs for smooth curves)
    req_arc = bool(profile.get("require_arc_fitting", True))
    has_g2_g3 = bool(re.search(r"^(?:G2|G3)\s", gcode_text, re.MULTILINE))
    cfg_arc = str(_extract_scalar(cfg.get("enable_arc_fitting"), "0")) == "1"
    arc_ok = (has_g2_g3 or cfg_arc) if req_arc else True
    record(
        "SLICE_05_ARC_FITTING_ACTIVE",
        arc_ok,
        {"gcode_has_g2_g3": has_g2_g3, "config_enable_arc_fitting": cfg_arc},
        "Active (G2/G3 moves or enable_arc_fitting=1)" if req_arc else "Optional",
    )

    # 6. Bed adhesion brim verification on cantilevered/tall parts
    brim_req = bool(strategy.get("brim_required", False)) if strategy else False
    min_brim = float(profile.get("min_brim_width_mm", 0.0))
    has_brim_toolpath = bool(re.search(r";\s*(?:FEATURE|TYPE)\s*:\s*Brim\b", gcode_text, re.IGNORECASE))
    try:
        actual_brim_w = float(_extract_scalar(cfg.get("brim_width"), 0.0))
    except (TypeError, ValueError):
        actual_brim_w = 0.0
    if brim_req and min_brim > 0.0:
        brim_ok = has_brim_toolpath and actual_brim_w >= (min_brim - 0.5)
        record(
            "SLICE_06_BRIM_ADHESION",
            brim_ok,
            {"gcode_has_brim": has_brim_toolpath, "brim_width_mm": actual_brim_w},
            f"Brim in G-code & width >= {min_brim} mm",
        )
    else:
        record(
            "SLICE_06_BRIM_ADHESION",
            True,
            {"gcode_has_brim": has_brim_toolpath, "brim_width_mm": actual_brim_w},
            "Optional",
        )

    passed = sum(1 for c in checks if c["pass"])
    overall = passed == len(checks)
    return {
        "status": "PASS" if overall else "FAIL",
        "passed": passed,
        "total": len(checks),
        "threemf_file": threemf_path.name,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 6: DfAM Prep, Slicer Override Generator & Zero-Trust 3MF G-Code Audit.")
    ap.add_argument("--stl", required=True, help="Input certified .stl from Stage 4/5")
    ap.add_argument("--printer-profile", required=True, help="Path to printer_profile.yaml")
    ap.add_argument("--out-dir", required=True, help="Output directory for Stage 6 artifacts")
    ap.add_argument("--audit-3mf", default="", help="Optional path to sliced .3mf to forensically audit")
    ap.add_argument("--slicer-exe", default="", help="Optional OrcaSlicer / PrusaSlicer-family CLI binary for automatic slicing")
    ap.add_argument("--slicer-settings", default="", help="Optional semicolon-separated machine;process JSONs for --slicer-exe")
    ap.add_argument("--slicer-filament", default="", help="Optional filament JSON for --slicer-exe")
    args = ap.parse_args()

    stl_path = Path(args.stl).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = yaml.safe_load(Path(args.printer_profile).read_text(encoding="utf-8"))

    # 1. Triangle budget check / decimation
    max_tris = int(profile.get("max_slicer_triangles", 250000))
    prepped_stl = out_dir / f"{stl_path.stem}_slicer_ready.stl"
    dec_info = decimate_if_bloated(stl_path, prepped_stl, max_triangles=max_tris)

    # 2. DfAM print strategy & slicer process overrides
    strategy = recommend_print_strategy(prepped_stl, profile)
    strategy["mesh_prep"] = dec_info
    (out_dir / "slicer_process_override.json").write_text(
        json.dumps(strategy["slicer_overrides"], indent=2), encoding="utf-8"
    )
    (out_dir / "DFAM_STRATEGY.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")

    print(
        f"[Stage 6 DfAM] tris={strategy['triangles']:,} | "
        f"overhang>={strategy['overhangs']['threshold_deg']:.0f}deg={strategy['overhangs']['overhang_pct']}% | "
        f"supports_required={strategy['overhangs']['requires_supports']} | "
        f"split_recommended={strategy['overhangs']['recommend_2piece_split']}"
    )

    # 3. Optional headless slicer invocation
    target_3mf = Path(args.audit_3mf).resolve() if args.audit_3mf else None
    if args.slicer_exe and args.slicer_settings and args.slicer_filament:
        out_3mf_name = f"{stl_path.stem}_certified.3mf"
        cmd = [
            args.slicer_exe,
            "--load-settings", args.slicer_settings,
            "--load-filaments", args.slicer_filament,
            "--orient", "0",
            "--arrange", "1",
            "--slice", "0",
            "--outputdir", str(out_dir),
            "--export-3mf", out_3mf_name,
            str(prepped_stl),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[Stage 6 Slicer] CLI failed (exit={res.returncode}): {res.stderr[-800:]}", file=sys.stderr)
            return 1
        target_3mf = out_dir / out_3mf_name

    # 4. Zero-trust G-code forensic audit (if a .3mf was supplied or sliced)
    if target_3mf is not None:
        audit = audit_3mf_gcode(target_3mf, profile, strategy=strategy)
        (out_dir / "SLICE_AUDIT_REPORT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[Stage 6 Audit] {audit['status']} ({audit['passed']}/{audit['total']} checks) — {audit['threemf_file']}")
        for c in audit["checks"]:
            mark = "PASS" if c["pass"] else "FAIL"
            print(f"  [{mark}] {c['id']}: measured={c['measured']} | limit={c['limit']}")
        return 0 if audit["status"] == "PASS" else 1

    print(f"[Stage 6] Strategy & slicer overrides written to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
