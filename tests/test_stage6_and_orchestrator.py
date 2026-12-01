"""
Stage 5 DfAM, Stage 6 Anti-Spaghetti G-Code Audit & Orchestrator Tests
======================================================================
Proves that:
  1. Thin-wall fault injection (< min_strut_wall_mm) is caught by DFAM_01_MIN_WALL_THICKNESS.
  2. Severe cantilevered overhangs trigger mandatory supports in Stage 5 & Stage 6.
  3. A sabotaged .3mf (Grid infill, missing Support toolpath, wrong layer height, no Brim)
     is BLOCKED by Stage 6 zero-trust G-code audit.
  4. A properly sliced .3mf (Gyroid, Support + Brim toolpaths, matching layer height, G2/G3 arcs)
     PASSES 6/6 Stage 6 assertions.
  5. End-to-end `run_pipeline.py` produces CERTIFIED state.json + engineering_report.html
     and supports `--resume`.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import manifold3d as m3d
import numpy as np
import pytest
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_pipeline  # noqa: E402
import stage5_verify_metrology as s5  # noqa: E402
import stage6_slice_and_audit as s6  # noqa: E402


def _make_mock_3mf(path: Path, config: dict, gcode: str) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/project_settings.config", json.dumps(config, indent=2))
        zf.writestr("Metadata/plate_1.gcode", gcode)
    return path


def _cantilever_stl(tmp_path: Path) -> Path:
    # Tall pedestal with a large horizontal overhanging shelf at Z=40 mm (requires supports!)
    base = m3d.Manifold.cube([60.0, 60.0, 8.0], center=True).translate([0.0, 0.0, 4.0])
    neck = m3d.Manifold.cylinder(34.0, 12.0, 12.0, 48).translate([0.0, 0.0, 7.0])
    shelf = m3d.Manifold.cube([90.0, 70.0, 14.0], center=True).translate([22.0, 0.0, 47.0])
    fused = (base + neck + shelf).to_mesh()
    mesh = trimesh.Trimesh(
        vertices=np.asarray(fused.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(fused.tri_verts, dtype=np.int64),
        process=False,
    )
    out = tmp_path / "cantilever.stl"
    mesh.export(out)
    return out


def test_fault_thin_wall_caught_by_stage5(tmp_path: Path) -> None:
    spec = yaml.safe_load((REPO_ROOT / "templates" / "SPEC.example.yaml").read_text(encoding="utf-8"))
    # Wafer-thin 0.7 mm sheet violates min_strut_wall_mm = 2.52 mm
    thin = trimesh.creation.box(extents=[60.0, 60.0, 0.70])
    thin.apply_translation([0.0, 0.0, 0.35])
    stl = tmp_path / "thin_plate.stl"
    thin.export(stl)

    rep = s5.verify_stl(stl, spec)
    checks = {c["id"]: c["pass"] for c in rep["checks"]}
    assert checks["DFAM_01_MIN_WALL_THICKNESS"] is False
    assert rep["dfam_analysis"]["wall_thickness_mm"]["p05_mm"] < 1.0


def test_cantilever_triggers_mandatory_supports(tmp_path: Path) -> None:
    profile = yaml.safe_load((REPO_ROOT / "templates" / "printer_profile.example.yaml").read_text(encoding="utf-8"))
    stl = _cantilever_stl(tmp_path)

    strategy = s6.recommend_print_strategy(stl, profile)
    assert strategy["overhangs"]["requires_supports"] is True
    assert strategy["overhangs"]["severe_overhang_area_mm2"] > 1000.0
    assert strategy["slicer_overrides"]["enable_support"] == "1"
    assert strategy["slicer_overrides"]["sparse_infill_pattern"] == "gyroid"


def test_stage6_blocks_spaghetti_3mf_regression(tmp_path: Path) -> None:
    """Simulates a silent slicer fallback: Grid infill, no supports, no brim, wrong layer height."""
    profile = yaml.safe_load((REPO_ROOT / "templates" / "printer_profile.example.yaml").read_text(encoding="utf-8"))
    profile["layer_height_mm"] = 0.12
    stl = _cantilever_stl(tmp_path)
    strategy = s6.recommend_print_strategy(stl, profile)

    bad_3mf = _make_mock_3mf(
        tmp_path / "bad_fallback.3mf",
        config={
            "layer_height": "0.2",
            "sparse_infill_pattern": "grid",
            "enable_support": "0",
            "enable_arc_fitting": "0",
            "brim_width": "0",
        },
        gcode="; total layer number: 250\n; FEATURE: Outer wall\nG1 X10 Y10 E1.2\n; FEATURE: Sparse infill\nG1 X20 Y20 E2.4\n" + ("G1 X1 Y1 E0.1\n" * 20),
    )

    audit = s6.audit_3mf_gcode(bad_3mf, profile, strategy=strategy)
    checks = {c["id"]: c["pass"] for c in audit["checks"]}
    assert audit["status"] == "FAIL"
    assert checks["SLICE_02_SUPPORT_ENFORCED"] is False
    assert checks["SLICE_03_SAFE_INFILL_PATTERN"] is False
    assert checks["SLICE_04_LAYER_HEIGHT_MATCH"] is False
    assert checks["SLICE_05_ARC_FITTING_ACTIVE"] is False
    assert checks["SLICE_06_BRIM_ADHESION"] is False


def test_stage6_passes_certified_3mf(tmp_path: Path) -> None:
    profile = yaml.safe_load((REPO_ROOT / "templates" / "printer_profile.example.yaml").read_text(encoding="utf-8"))
    profile["layer_height_mm"] = 0.12
    stl = _cantilever_stl(tmp_path)
    strategy = s6.recommend_print_strategy(stl, profile)

    good_3mf = _make_mock_3mf(
        tmp_path / "good_certified.3mf",
        config={
            "layer_height": "0.12",
            "sparse_infill_pattern": "gyroid",
            "enable_support": "1",
            "enable_arc_fitting": "1",
            "brim_width": "8",
        },
        gcode=(
            "; total layer number: 450\n"
            "; FEATURE: Brim\nG1 X5 Y5 E0.5\n"
            "; FEATURE: Support\nG1 X15 Y15 E1.5\n"
            "; FEATURE: Outer wall\nG2 X20 Y20 I2 J0 E2.2\n"
            + ("G1 X10 Y10 E0.1\n" * 20)
        ),
    )

    audit = s6.audit_3mf_gcode(good_3mf, profile, strategy=strategy)
    assert audit["status"] == "PASS", audit
    assert audit["passed"] == audit["total"] == 6


def test_orchestrator_end_to_end_and_resume(tmp_path: Path) -> None:
    # Build a clean organic core that connects the mounting boss & dual dowel pins in SPEC.example.yaml
    core = m3d.Manifold.cube([72.0, 42.0, 118.0], center=True).translate([0.0, 0.0, 62.0]).to_mesh()
    organic_stl = tmp_path / "organic_body.stl"
    trimesh.Trimesh(
        vertices=np.asarray(core.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(core.tri_verts, dtype=np.int64),
        process=False,
    ).export(organic_stl)

    run_dir = tmp_path / "runs" / "v001_test"
    state = run_pipeline.run_orchestrator(
        spec_path=REPO_ROOT / "templates" / "SPEC.example.yaml",
        run_dir=run_dir,
        profile_path=REPO_ROOT / "templates" / "printer_profile.example.yaml",
        organic_stl=organic_stl,
        skip_ai3d=True,
        generate_fit_gauge=True,
    )
    assert state["overall_status"] == "CERTIFIED", state
    assert (run_dir / "state.json").exists()
    assert (run_dir / "engineering_report.html").exists()
    assert (run_dir / "stage4_cad" / "fit_gauge_coupon.stl").exists()
    assert (run_dir / "stage6_slicer" / "slicer_process_override.json").exists()

    # Verify --resume cleanly preserves CERTIFIED state
    resumed = run_pipeline.run_orchestrator(
        spec_path=REPO_ROOT / "templates" / "SPEC.example.yaml",
        run_dir=run_dir,
        profile_path=REPO_ROOT / "templates" / "printer_profile.example.yaml",
        organic_stl=organic_stl,
        skip_ai3d=True,
        resume=True,
    )
    assert resumed["overall_status"] == "CERTIFIED"


def test_stage1_birefnet_matting_and_manifest(tmp_path: Path) -> None:
    """Verify Stage 1 local BiRefNet ONNX matting preprocessing/postprocessing and HF manifest entries."""
    from PIL import Image
    import download_models as dm
    import stage1_prepare_views as s1

    # 1. Confirm BiRefNet Lite & General HuggingFace ONNX entries exist in MODEL_MANIFEST
    matting_entries = {m["filename"]: m["url"] for m in dm.MODEL_MANIFEST if m["engine"].startswith("matting")}
    assert "birefnet_lite.onnx" in matting_entries
    assert "birefnet_general.onnx" in matting_entries
    assert all(u.startswith("https://huggingface.co/onnx-community/BiRefNet") for u in matting_entries.values())

    # 2. Verify BiRefNet tensor normalization, sigmoid logit conversion, and alpha mask restoration
    class _FakeInput:
        name = "input_image"

    class _MockOrtSession:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feeds):
            tensor = feeds["input_image"]
            assert tensor.shape == (1, 3, 256, 256)
            assert tensor.dtype == np.float32
            # Return raw logits: bright center square (+8.0 -> alpha~255), cluttered border (-8.0 -> alpha~0)
            logits = np.full((1, 1, 256, 256), -8.0, dtype=np.float32)
            logits[:, :, 64:192, 64:192] = 8.0
            return [logits]

    # Cluttered non-white background photo (wood-desk brown) with gray object in center
    img = Image.new("RGB", (320, 240), (120, 82, 54))
    rgba = s1.extract_foreground_birefnet(img, tmp_path / "dummy.onnx", input_size=256, session=_MockOrtSession())
    assert rgba.mode == "RGBA"
    assert rgba.size == (320, 240)
    alpha = np.array(rgba)[:, :, 3]
    assert alpha[0, 0] < 10       # cluttered corner cleanly keyed out
    assert alpha[120, 160] > 245  # center subject preserved solidly

    # 3. Verify auto mode falls back cleanly to pure-white flood-fill when no ONNX model is present
    studio = Image.new("RGB", (128, 128), (255, 255, 255))
    for y in range(32, 96):
        for x in range(32, 96):
            studio.putpixel((x, y), (184, 184, 184))
    out_rgba, backend = s1.extract_foreground_rgba(studio, bg_mode="auto", bg_model=None)
    assert backend == "white_floodfill"
    assert np.array(out_rgba)[0, 0, 3] == 0
    assert np.array(out_rgba)[64, 64, 3] == 255

