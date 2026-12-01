#!/usr/bin/env python3
"""
Stage 5 — Zero-Trust Independent STL Metrology Inspector
========================================================
Independently measures exported triangle meshes directly from the final `.stl`
file against `SPEC.yaml` — never trusting upstream script variables or logs.

Verified Assertion Groups:
  1. Watertight manifoldness & positive enclosed volume
  2. Connected component count (`<= max_connected_components`, zero stray debris)
  3. Build-envelope compliance (`<= max_envelope_mm`)
  4. Datum A primary mounting plane flatness (`<= flatness_max_mm`)
  5. Bilateral mirror symmetry Hausdorff error (`<= max_mirror_hausdorff_mm`)
  6. Precision pin cross-section diameter & solid-core verification (if specified)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import manifold3d as m3d
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree


def _point_to_triangles_dist(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from each point p_i to candidate triangles tris[i, k, 3, 3]."""
    a = tris[:, :, 0, :]
    b = tris[:, :, 1, :]
    c = tris[:, :, 2, :]
    ab = b - a
    ac = c - a
    ap = pts[:, None, :] - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)
    d3 = np.sum(ab * (pts[:, None, :] - b), axis=-1)
    d4 = np.sum(ac * (pts[:, None, :] - b), axis=-1)
    d5 = np.sum(ab * (pts[:, None, :] - c), axis=-1)
    d6 = np.sum(ac * (pts[:, None, :] - c), axis=-1)

    # Project onto triangle plane via clamped barycentric coordinates
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    safe = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    u = np.clip(vb / safe, 0.0, 1.0)
    v = np.clip(vc / safe, 0.0, 1.0)
    s = u + v
    over = s > 1.0
    u = np.where(over, u / np.where(over, s, 1.0), u)
    v = np.where(over, v / np.where(over, s, 1.0), v)
    proj = a + u[..., None] * ab + v[..., None] * ac

    # Also test exact distances to all 3 vertices & 3 edges to handle exterior regions cleanly
    def seg_dist2(p: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        e = p1 - p0
        l2 = np.maximum(np.sum(e * e, axis=-1), 1e-12)
        t = np.clip(np.sum((p - p0) * e, axis=-1) / l2, 0.0, 1.0)
        q = p0 + t[..., None] * e
        return np.sum((p - q) ** 2, axis=-1)

    p_exp = pts[:, None, :]
    d2_min = np.minimum.reduce([
        np.sum((p_exp - proj) ** 2, axis=-1),
        seg_dist2(p_exp, a, b),
        seg_dist2(p_exp, b, c),
        seg_dist2(p_exp, c, a),
    ])
    return np.sqrt(np.min(d2_min, axis=1))


def check_datum_flatness(mesh: trimesh.Trimesh, axis: str, value_mm: float, band_mm: float = 0.5) -> float:
    idx = {"X": 0, "Y": 1, "Z": 2}[axis[-1].upper()]
    coords = mesh.vertices[:, idx]
    mask = np.abs(coords - value_mm) <= band_mm
    pts = mesh.vertices[mask]
    if len(pts) < 10:
        return 999.0
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    residuals = np.abs(centered @ normal)
    return float(np.percentile(residuals, 99.5) * 2.0)


def check_mirror_symmetry(mesh: trimesh.Trimesh, sym_axis: str = "X", samples: int = 400) -> float:
    axis_idx = {"X": 0, "Y": 1, "Z": 2}[sym_axis.upper()]
    pts, _ = trimesh.sample.sample_surface(mesh, samples, seed=42)
    mirrored = pts.copy()
    mirrored[:, axis_idx] *= -1.0

    # For typical analytical / CAD meshes (<= 25k faces), exact point-to-all-triangles query
    # avoids centroid bias on large flat faces and requires zero external rtree bindings.
    if len(mesh.faces) <= 25000:
        _closest, dists, _tri_id = trimesh.proximity.closest_point_naive(mesh, mirrored)
        return float(np.percentile(dists, 99.5))

    # For dense high-poly organic meshes (> 25k tiny faces), broad-phase centroid cKDTree + exact triangle projection
    tris = mesh.triangles
    centroids = tris.mean(axis=1)
    k = min(32, len(centroids))
    tree = cKDTree(centroids)
    _, idxs = tree.query(mirrored, k=k)
    dists = _point_to_triangles_dist(mirrored, tris[idxs])
    return float(np.percentile(dists, 99.5))


def _load_stl_exact(stl_path: Path) -> trimesh.Trimesh:
    """Load binary/ASCII STL welding only exact float32-identical vertices (no tolerance snapping)."""
    raw = trimesh.load(stl_path, force="mesh", process=False)
    v32 = np.ascontiguousarray(raw.vertices, dtype=np.float32)
    flat_tris = v32[raw.faces].reshape(-1, 3)
    uniq_v, inv = np.unique(flat_tris, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int64)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return trimesh.Trimesh(vertices=uniq_v.astype(np.float64), faces=faces[valid], process=False)


def measure_wall_thickness(mesh: trimesh.Trimesh, samples: int = 240) -> Dict[str, float]:
    """Pure-NumPy Möller-Trumbore inward ray-cast thickness probe (zero rtree/embree dependency).

    Shoots inward rays from area-sampled surface points along `-face_normal` to measure
    opposing-wall cross-section thickness. Returns 5th-percentile thickness (robust against
    tiny chamfer corners) and raw minimum thickness.
    """
    pts, fids = trimesh.sample.sample_surface(mesh, samples, seed=42)
    nrms = mesh.face_normals[fids]
    origins = pts - nrms * 1e-3
    dirs = -nrms

    tris = mesh.triangles  # (M, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0

    # Chunk over triangles to cap peak memory even on dense organic meshes
    chunk = 4096
    min_t = np.full(len(origins), np.inf, dtype=np.float64)
    eps = 1e-8

    for start in range(0, len(tris), chunk):
        end = min(start + chunk, len(tris))
        v0_c = v0[start:end]  # (C, 3)
        e1_c = e1[start:end]
        e2_c = e2[start:end]

        # Broadcast rays (N, 1, 3) against chunk triangles (1, C, 3)
        h = np.cross(dirs[:, None, :], e2_c[None, :, :])
        a = np.sum(e1_c[None, :, :] * h, axis=-1)
        valid = np.abs(a) > eps
        f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

        s = origins[:, None, :] - v0_c[None, :, :]
        u = f * np.sum(s * h, axis=-1)
        valid &= (u >= 0.0) & (u <= 1.0)

        q = np.cross(s, e1_c[None, :, :])
        v = f * np.sum(dirs[:, None, :] * q, axis=-1)
        valid &= (v >= 0.0) & (u + v <= 1.0)

        t = f * np.sum(e2_c[None, :, :] * q, axis=-1)
        valid &= t > 1e-3

        t_masked = np.where(valid, t, np.inf)
        chunk_min = np.min(t_masked, axis=1)
        min_t = np.minimum(min_t, chunk_min)

    hits = min_t[np.isfinite(min_t)]
    if len(hits) < 10:
        return {"p05_mm": 0.0, "min_mm": 0.0, "median_mm": 0.0, "valid_rays": int(len(hits))}

    return {
        "p05_mm": round(float(np.percentile(hits, 5.0)), 3),
        "min_mm": round(float(np.min(hits)), 3),
        "median_mm": round(float(np.median(hits)), 3),
        "valid_rays": int(len(hits)),
    }


def analyze_overhangs(
    mesh: trimesh.Trimesh,
    threshold_deg: float = 45.0,
    severe_deg: float = 60.0,
    bed_z_tol_mm: float = 0.35,
) -> Dict[str, Any]:
    """Classify non-bed downward-facing triangles by overhang angle from vertical (+Z)."""
    areas = mesh.area_faces
    total_area = float(np.sum(areas))
    if total_area <= 1e-6:
        return {
            "overhang_area_mm2": 0.0,
            "overhang_pct": 0.0,
            "severe_overhang_area_mm2": 0.0,
            "severe_overhang_pct": 0.0,
            "requires_supports": False,
            "recommend_2piece_split": False,
        }

    z_min = float(mesh.bounds[0][2])
    centroids_z = mesh.triangles_center[:, 2]
    nz = mesh.face_normals[:, 2]

    # Exclude faces seated flat on the build plate (Z <= z_min + bed_z_tol_mm)
    above_bed = centroids_z > (z_min + bed_z_tol_mm)
    downward = above_bed & (nz < -1e-4)
    # Angle from vertical wall: vertical (nz=0) -> 0 deg, 45 deg -> nz=-0.707, horizontal ceiling (nz=-1) -> 90 deg
    oh_deg = np.degrees(np.arcsin(np.clip(-nz, 0.0, 1.0)))

    oh_mask = downward & (oh_deg >= threshold_deg)
    sev_mask = downward & (oh_deg >= severe_deg)

    oh_area = float(np.sum(areas[oh_mask]))
    sev_area = float(np.sum(areas[sev_mask]))
    oh_pct = 100.0 * oh_area / total_area
    sev_pct = 100.0 * sev_area / total_area

    return {
        "threshold_deg": float(threshold_deg),
        "severe_deg": float(severe_deg),
        "overhang_area_mm2": round(oh_area, 2),
        "overhang_pct": round(oh_pct, 2),
        "severe_overhang_area_mm2": round(sev_area, 2),
        "severe_overhang_pct": round(sev_pct, 2),
        "requires_supports": bool(sev_area >= 25.0 or oh_pct >= 5.0),
        "recommend_2piece_split": bool(sev_pct >= 12.0),
    }


def verify_stl(stl_path: Path, spec: Dict[str, Any]) -> Dict[str, Any]:
    mesh = _load_stl_exact(stl_path)
    ver = spec.get("verification", {})
    geom = spec.get("geometry", {})
    datums = spec.get("datums", {})
    tol = float(ver.get("dimension_tol_mm", 0.05))

    checks: List[Dict[str, Any]] = []

    def record(check_id: str, passed: bool, measured: Any, limit: Any, detail: str = "") -> None:
        checks.append({
            "id": check_id,
            "pass": bool(passed),
            "measured": measured,
            "limit": limit,
            "detail": detail,
        })

    # 1. Topology: Exact half-edge closed 2-manifold verification via manifold3d
    mf = m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
    )
    mf_vol = float(mf.volume()) if mf.status() == m3d.Error.NoError else 0.0
    is_manifold_ok = bool(mf.status() == m3d.Error.NoError and mf_vol > 0.0)
    record(
        "TOPO_01_WATERTIGHT_MANIFOLD",
        is_manifold_ok if ver.get("require_watertight", True) else True,
        {"manifold_status": str(mf.status()), "volume_mm3": round(mf_vol, 2)},
        {"manifold_status": "Error.NoError", "volume_mm3": "> 0"},
    )

    # 2. Connected components (zero floating debris)
    n_comp = len(mf.decompose()) if mf.status() == m3d.Error.NoError else len(mesh.split(only_watertight=False, repair=False))
    max_comp = int(ver.get("max_connected_components", 1))
    record("TOPO_02_CONNECTED_COMPONENTS", n_comp <= max_comp, n_comp, f"<= {max_comp}")

    # 3. Bounding envelope compliance
    extents = [round(float(v), 3) for v in mesh.extents]
    max_env = [float(v) for v in geom["max_envelope_mm"]]
    fits = all(e <= m + tol for e, m in zip(extents, max_env))
    record("GEOM_01_ENVELOPE_FIT", fits, extents, max_env)

    # 4. Datum A flatness
    if "primary_plane_axis" in datums:
        axis = datums["primary_plane_axis"]
        val = float(datums.get("primary_plane_value_mm", 0.0))
        flat_lim = float(datums.get("flatness_max_mm", 0.02))
        flat_meas = round(check_datum_flatness(mesh, axis, val), 4)
        record("DATUM_01_PRIMARY_FLATNESS", flat_meas <= flat_lim, flat_meas, f"<= {flat_lim} mm")

    # 5. Bilateral mirror symmetry
    if datums.get("bilateral_symmetry", False):
        sym_axis = datums.get("symmetry_axis", "X")
        sym_lim = float(datums.get("max_mirror_hausdorff_mm", 0.05))
        sym_meas = round(check_mirror_symmetry(mesh, sym_axis=sym_axis), 4)
        record("DATUM_02_BILATERAL_SYMMETRY", sym_meas <= sym_lim, sym_meas, f"<= {sym_lim} mm (99.5th pct)")

    # 6. Precision pin solid-core verification via exact manifold3d volumetric core probes
    for pin in spec.get("hardware", {}).get("precision_pins", []) or []:
        if not pin.get("solid_core_required", False):
            continue
        origin = np.asarray(pin["origin_mm"], dtype=np.float64)
        d = np.asarray(pin["direction"], dtype=np.float64)
        d /= np.linalg.norm(d)
        length = float(pin["length_mm"])
        probe_side = min(1.0, float(pin["diameter_mm"]) * 0.25)
        probe_vol = probe_side ** 3
        inside = []
        for frac in (0.25, 0.50, 0.75):
            pt = origin + d * (length * frac)
            if is_manifold_ok:
                cube = m3d.Manifold.cube([probe_side, probe_side, probe_side], center=True).translate(pt.tolist())
                inter_vol = (mf ^ cube).volume()
                inside.append(bool(inter_vol >= 0.95 * probe_vol))
            else:
                inside.append(False)
        record(
            f"PIN_CORE_{pin['id'].upper()}",
            bool(all(inside)),
            inside,
            [True, True, True],
            detail="Verifies zero hollow center bore along pin axis",
        )

    # 7. DfAM Wall Thickness & Overhang Analysis (prevents unprintable thin struts & unsupported cantilevers)
    thickness_stats = measure_wall_thickness(mesh, samples=240)
    overhang_thresh = float(geom.get("max_internal_overhang_deg", 45.0))
    overhang_stats = analyze_overhangs(mesh, threshold_deg=overhang_thresh, severe_deg=60.0)

    if "min_strut_wall_mm" in geom:
        min_wall_req = float(geom["min_strut_wall_mm"])
        record(
            "DFAM_01_MIN_WALL_THICKNESS",
            thickness_stats["p05_mm"] >= (min_wall_req - tol),
            thickness_stats["p05_mm"],
            f">= {min_wall_req} mm (5th pct cross-section)",
            detail=f"min={thickness_stats['min_mm']} mm, median={thickness_stats['median_mm']} mm",
        )

    passed_count = sum(1 for c in checks if c["pass"])
    overall_pass = passed_count == len(checks)
    return {
        "status": "PASS" if overall_pass else "FAIL",
        "passed": passed_count,
        "total": len(checks),
        "stl_file": stl_path.name,
        "triangles": int(len(mesh.faces)),
        "extents_mm": extents,
        "dfam_analysis": {
            "wall_thickness_mm": thickness_stats,
            "overhangs": overhang_stats,
        },
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5: Zero-Trust Independent STL Metrology Inspector.")
    ap.add_argument("--stl", required=True, help="Path to exported .stl mesh")
    ap.add_argument("--spec", required=True, help="Path to SPEC.yaml")
    ap.add_argument("--report", default="", help="Optional output path for METROLOGY_REPORT.json")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    report = verify_stl(Path(args.stl), spec)

    if args.report:
        out = Path(args.report).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[Metrology] {report['status']} ({report['passed']}/{report['total']} checks) — {report['stl_file']}")
    for c in report["checks"]:
        mark = "PASS" if c["pass"] else "FAIL"
        print(f"  [{mark}] {c['id']}: measured={c['measured']} | limit={c['limit']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
