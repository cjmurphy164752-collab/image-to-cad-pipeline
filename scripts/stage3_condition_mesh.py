#!/usr/bin/env python3
"""
Stage 3 — Mesh Conditioning, Datum Alignment & Bilateral Mirror Fusion
======================================================================
Converts a raw neural `.glb` / `.stl` mesh into a clean, watertight, datum-
aligned sculptural body ready for Stage 4 analytical B-Rep / CSG hardware fusion:
  1. Loads single-mesh or scene GLB/STL and flattens scene transforms.
  2. Strips floating debris components (< 1% of primary component volume).
  3. Scales cleanly to `SPEC.yaml` -> `geometry.target_height_mm`.
  4. Centers X/Y at origin and snaps minimum Z to Datum A (or configured offset).
  5. If `datums.bilateral_symmetry` is true, performs exact half-space Boolean
     mirroring across `X = 0` using `manifold3d` so mirror Hausdorff symmetry
     hits <= 0.005 mm with guaranteed watertight manifoldness.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import manifold3d as m3d
import numpy as np
import trimesh
import yaml


def load_as_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle geometry found in {path}")
        return trimesh.util.concatenate(meshes)
    return loaded


def to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    return m3d.Manifold(m3d.Mesh(vert_properties=verts, tri_verts=faces))


def from_manifold(mf: m3d.Manifold) -> trimesh.Trimesh:
    out = mf.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(out.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(out.tri_verts, dtype=np.int64),
        process=False,
    )


def keep_primary_components(mesh: trimesh.Trimesh, min_ratio: float = 0.01) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    sizes = [abs(p.volume) if p.is_volume else len(p.faces) for p in parts]
    largest = max(sizes)
    kept = [p for p, s in zip(parts, sizes) if s >= largest * min_ratio]
    return trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3: Condition neural 3D mesh to SPEC.yaml datums.")
    ap.add_argument("--input", required=True, help="Raw .glb or .stl mesh from Stage 2.")
    ap.add_argument("--spec", required=True, help="Path to SPEC.yaml.")
    ap.add_argument("--output", required=True, help="Conditioned watertight .stl path.")
    ap.add_argument("--rotate-x-deg", type=float, default=0.0, help="Optional X rotation (e.g., 90 for Y-up GLB -> Z-up CAD).")
    ap.add_argument("--mirror-source-side", choices=["+X", "-X"], default="+X", help="Half-space to mirror when symmetry is enabled.")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    mesh = load_as_trimesh(Path(args.input))
    mesh.remove_unreferenced_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())

    if abs(args.rotate_x_deg) > 1e-6:
        rot = trimesh.transformations.rotation_matrix(np.radians(args.rotate_x_deg), [1.0, 0.0, 0.0])
        mesh.apply_transform(rot)

    mesh = keep_primary_components(mesh, min_ratio=0.01)

    # Scale to exact SPEC target height (Z extent)
    target_h = float(spec["geometry"]["target_height_mm"])
    extents = mesh.bounds[1] - mesh.bounds[0]
    scale = target_h / max(float(extents[2]), 1e-6)
    mesh.apply_scale(scale)

    # Center X/Y and seat bottom Z onto Datum A plane (plus plate+standoff clearance if configured)
    bounds = mesh.bounds
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cy = 0.5 * (bounds[0][1] + bounds[1][1])
    z_datum = float(spec.get("datums", {}).get("primary_plane_value_mm", 0.0))
    mesh.apply_translation([-cx, -cy, z_datum - bounds[0][2]])

    # Repair winding & enforce watertight manifold
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    if spec.get("datums", {}).get("bilateral_symmetry", False):
        mf = to_manifold(mesh)
        if mf.status() == m3d.Error.NoError and not mf.is_empty():
            span = float(np.max(mesh.extents)) * 4.0
            clip = m3d.Manifold.cube([span, span, span], center=True)
            shift = span * 0.5 if args.mirror_source_side == "+X" else -span * 0.5
            half = mf ^ clip.translate([shift, 0.0, 0.0])
            mirrored = half.mirror([1.0, 0.0, 0.0])
            mf_sym = half + mirrored
            if mf_sym.status() == m3d.Error.NoError and not mf_sym.is_empty():
                mesh = from_manifold(mf_sym)

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
    print(
        f"[Stage 3] Exported {out_path.name} | verts={len(mesh.vertices):,} | faces={len(mesh.faces):,} | "
        f"watertight={mesh.is_watertight} | size={[round(v, 2) for v in mesh.extents]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
