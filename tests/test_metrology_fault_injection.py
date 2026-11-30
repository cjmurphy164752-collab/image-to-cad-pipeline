"""
Adversarial Fault-Injection Test Suite (`tests/test_metrology_fault_injection.py`)
=================================================================================
Tests the tester! Proves that:
  1. Example SPEC.yaml & printer_profile.yaml validate cleanly against JSON Schemas.
  2. A clean hybrid hardware part built from SPEC.example.yaml passes 100% of
     Zero-Trust Metrology checks.
  3. 5 deliberately sabotaged meshes (floating debris, non-manifold hole, warped
     Datum A plane, bilateral asymmetry, and envelope violation) are ALL caught
     with the exact expected check ID failing.
  4. Physical fit gauge generation produces a watertight calibration coupon.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_fit_gauge  # noqa: E402
import stage4_hybrid_cad_fusion as s4  # noqa: E402
import stage5_verify_metrology as s5  # noqa: E402


@pytest.fixture
def example_spec() -> dict:
    return yaml.safe_load((REPO_ROOT / "templates" / "SPEC.example.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def clean_part_stl(tmp_path: Path, example_spec: dict) -> Path:
    # Build clean connected solid: mounting plate + boss + simple central body connecting the precision pins
    import manifold3d as m3d

    hw = s4.build_hardware_manifold(example_spec)
    body = m3d.Manifold.cube([70.0, 40.0, 95.0], center=True).translate([0.0, 0.0, 62.0])
    fused = (hw + body).to_mesh()
    mesh = trimesh.Trimesh(
        vertices=np.asarray(fused.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(fused.tri_verts, dtype=np.int64),
        process=False,
    )
    stl_path = tmp_path / "clean_part.stl"
    mesh.export(stl_path)
    return stl_path


def _check_map(report: dict) -> dict:
    return {c["id"]: c["pass"] for c in report["checks"]}


def test_schemas_validate_examples(example_spec: dict) -> None:
    spec_schema = json.loads((REPO_ROOT / "schemas" / "spec_schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=example_spec, schema=spec_schema)

    profile = yaml.safe_load((REPO_ROOT / "templates" / "printer_profile.example.yaml").read_text(encoding="utf-8"))
    prof_schema = json.loads((REPO_ROOT / "schemas" / "printer_profile_schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=profile, schema=prof_schema)


def test_clean_part_passes_all_metrology(clean_part_stl: Path, example_spec: dict) -> None:
    rep = s5.verify_stl(clean_part_stl, example_spec)
    assert rep["status"] == "PASS", rep


def test_fault_floating_stray_debris_caught(clean_part_stl: Path, example_spec: dict, tmp_path: Path) -> None:
    mesh = trimesh.load(clean_part_stl, force="mesh")
    debris = trimesh.creation.box(extents=[2.0, 2.0, 2.0]).apply_translation([50.0, 50.0, 50.0])
    bad = trimesh.util.concatenate([mesh, debris])
    out = tmp_path / "bad_debris.stl"
    bad.export(out)

    rep = s5.verify_stl(out, example_spec)
    assert rep["status"] == "FAIL"
    assert _check_map(rep)["TOPO_02_CONNECTED_COMPONENTS"] is False


def test_fault_open_non_manifold_caught(clean_part_stl: Path, example_spec: dict, tmp_path: Path) -> None:
    mesh = trimesh.load(clean_part_stl, force="mesh")
    # Delete 5 faces to punch a non-watertight hole
    bad = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces[:-5].copy(), process=False)
    out = tmp_path / "bad_open.stl"
    bad.export(out)

    rep = s5.verify_stl(out, example_spec)
    assert rep["status"] == "FAIL"
    assert _check_map(rep)["TOPO_01_WATERTIGHT_MANIFOLD"] is False


def test_fault_warped_datum_plane_caught(clean_part_stl: Path, example_spec: dict, tmp_path: Path) -> None:
    mesh = trimesh.load(clean_part_stl, force="mesh")
    verts = mesh.vertices.copy()
    bottom_mask = np.abs(verts[:, 2] - 0.0) < 0.05
    # Warp bottom Datum A plane by 0.25 mm wave
    verts[bottom_mask, 2] += 0.25 * np.sin(verts[bottom_mask, 0] * 0.1)
    bad = trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), process=False)
    out = tmp_path / "bad_warp.stl"
    bad.export(out)

    rep = s5.verify_stl(out, example_spec)
    assert rep["status"] == "FAIL"
    assert _check_map(rep)["DATUM_01_PRIMARY_FLATNESS"] is False


def test_fault_asymmetry_caught(clean_part_stl: Path, example_spec: dict, tmp_path: Path) -> None:
    mesh = trimesh.load(clean_part_stl, force="mesh")
    verts = mesh.vertices.copy()
    # Shift +X side outward by 2.0 mm to break bilateral symmetry
    verts[verts[:, 0] > 10.0, 0] += 2.0
    bad = trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), process=False)
    out = tmp_path / "bad_asym.stl"
    bad.export(out)

    rep = s5.verify_stl(out, example_spec)
    assert rep["status"] == "FAIL"
    assert _check_map(rep)["DATUM_02_BILATERAL_SYMMETRY"] is False


def test_fault_envelope_violation_caught(clean_part_stl: Path, example_spec: dict, tmp_path: Path) -> None:
    mesh = trimesh.load(clean_part_stl, force="mesh")
    mesh.apply_scale(4.0)
    out = tmp_path / "bad_oversize.stl"
    mesh.export(out)

    rep = s5.verify_stl(out, example_spec)
    assert rep["status"] == "FAIL"
    assert _check_map(rep)["GEOM_01_ENVELOPE_FIT"] is False


def test_fit_gauge_is_watertight() -> None:
    gauge = make_fit_gauge.build_fit_gauge(pin_diam_mm=6.0, hole_diam_mm=4.5)
    assert gauge.is_watertight
    assert gauge.volume > 5000.0
