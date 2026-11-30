#!/usr/bin/env python3
"""
Unified Stateful Pipeline Orchestrator (`scripts/run_pipeline.py`)
==================================================================
Single-command, resumable state-machine runner for Stages 0 -> 6:
  - Stage 0: JSON Schema validation (`SPEC.yaml` + `printer_profile.yaml`)
  - Stage 1: Multi-view clay normalization & Gate 1 epipolar audit (when `--views-dir` provided)
  - Stage 2: Local 3-Engine AI-3D Ensemble (optional; skipped with `--skip-ai3d`)
  - Stage 3: Mesh conditioning, scale lock & Datum A seating (when organic mesh present)
  - Stage 4: Hybrid B-Rep / CSG fusion (`manifold3d` STL + FreeCAD `.FCMacro`)
  - Stage 5: Zero-Trust Independent Metrology + DfAM Wall-Thickness & Overhang audit
  - Stage 6: Last-Mile DfAM prep, slicer overrides & optional `.3mf` G-code forensic audit

Persists `state.json` after every stage (supporting `--resume`) and generates a
self-contained `engineering_report.html` sign-off sheet.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SCHEMAS_DIR = REPO_ROOT / "schemas"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_utc"] = _now_iso()
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _run_py(script: str, args: List[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPTS_DIR / script), *args]
    return subprocess.run(cmd, capture_output=True, text=True)


def validate_schemas(spec_path: Path, profile_path: Optional[Path]) -> Dict[str, Any]:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_schema = json.loads((SCHEMAS_DIR / "spec_schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=spec, schema=spec_schema)

    profile: Dict[str, Any] = {}
    if profile_path is not None:
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
        prof_schema = json.loads((SCHEMAS_DIR / "printer_profile_schema.json").read_text(encoding="utf-8"))
        jsonschema.validate(instance=profile, schema=prof_schema)
    return {"spec": spec, "profile": profile}


def render_html_report(
    run_dir: Path,
    state: Dict[str, Any],
    spec: Dict[str, Any],
    metrology: Optional[Dict[str, Any]],
    dfam: Optional[Dict[str, Any]],
    slice_audit: Optional[Dict[str, Any]],
) -> Path:
    """Emit a self-contained Swiss/DIN engineering sign-off HTML report."""
    overall = state.get("overall_status", "IN_PROGRESS")
    badge_bg = "#12261E" if overall == "CERTIFIED" else "#2B1418"
    badge_fg = "#7EE787" if overall == "CERTIFIED" else "#F85149"
    badge_bd = "#2EA043" if overall == "CERTIFIED" else "#DA3633"

    def esc(val: Any) -> str:
        return html.escape(str(val))

    stage_rows = []
    for st_name, info in state.get("stages", {}).items():
        st = info.get("status", "PENDING")
        col = "#3FB950" if st in ("PASS", "SKIPPED") else ("#F85149" if st == "FAIL" else "#D29922")
        stage_rows.append(
            f"<tr><td><code>{esc(st_name)}</code></td>"
            f"<td style='color:{col};font-weight:700'>{esc(st)}</td>"
            f"<td>{esc(info.get('detail', ''))}</td></tr>"
        )

    metro_rows = []
    if metrology:
        for c in metrology.get("checks", []):
            ok = c["pass"]
            col = "#3FB950" if ok else "#F85149"
            metro_rows.append(
                f"<tr><td><code>{esc(c['id'])}</code></td>"
                f"<td style='color:{col};font-weight:700'>{'PASS' if ok else 'FAIL'}</td>"
                f"<td><code>{esc(c['measured'])}</code></td>"
                f"<td><code>{esc(c['limit'])}</code></td>"
                f"<td>{esc(c.get('detail', ''))}</td></tr>"
            )

    audit_rows = []
    if slice_audit:
        for c in slice_audit.get("checks", []):
            ok = c["pass"]
            col = "#3FB950" if ok else "#F85149"
            audit_rows.append(
                f"<tr><td><code>{esc(c['id'])}</code></td>"
                f"<td style='color:{col};font-weight:700'>{'PASS' if ok else 'FAIL'}</td>"
                f"<td><code>{esc(c['measured'])}</code></td>"
                f"<td><code>{esc(c['limit'])}</code></td></tr>"
            )

    dfam_summary = ""
    if metrology and "dfam_analysis" in metrology:
        da = metrology["dfam_analysis"]
        wt = da.get("wall_thickness_mm", {})
        oh = da.get("overhangs", {})
        dfam_summary = (
            f"<div class='kpi-grid'>"
            f"<div class='kpi'><div class='k-lbl'>5th-PCT WALL THICKNESS</div><div class='k-val'>{esc(wt.get('p05_mm', '?'))} mm</div></div>"
            f"<div class='kpi'><div class='k-lbl'>OVERHANG >= {esc(oh.get('threshold_deg', 45))}°</div><div class='k-val'>{esc(oh.get('overhang_pct', '?'))}%</div></div>"
            f"<div class='kpi'><div class='k-lbl'>SUPPORTS REQUIRED</div><div class='k-val'>{esc(oh.get('requires_supports', '?'))}</div></div>"
            f"<div class='kpi'><div class='k-lbl'>2-PIECE SPLIT ADVISED</div><div class='k-val'>{esc(oh.get('recommend_2piece_split', '?'))}</div></div>"
            f"</div>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Engineering Sign-Off — {esc(spec.get('project', {}).get('name', 'part'))}</title>
<style>
  body {{ background:#0D1117; color:#E6EDF3; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; margin:0; padding:32px; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  .hdr {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #2A3241; padding-bottom:18px; margin-bottom:24px; }}
  h1 {{ margin:0 0 6px 0; font-size:24px; letter-spacing:0.04em; color:#F0F6FC; }}
  .sub {{ color:#8B949E; font-size:13px; }}
  .badge {{ background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_bd}; padding:8px 16px; font-weight:700; font-size:14px; letter-spacing:0.08em; }}
  h2 {{ font-size:14px; color:#58A6FF; letter-spacing:0.08em; text-transform:uppercase; margin:28px 0 10px 0; }}
  table {{ width:100%; border-collapse:collapse; background:#131720; border:1px solid #2A3241; font-size:13px; }}
  th, td {{ text-align:left; padding:9px 12px; border-bottom:1px solid #212836; }}
  th {{ color:#8B949E; font-size:11px; text-transform:uppercase; background:#11161F; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:12px; }}
  .kpi {{ background:#131720; border:1px solid #2A3241; padding:14px; }}
  .k-lbl {{ font-size:11px; color:#8B949E; margin-bottom:6px; }}
  .k-val {{ font-size:18px; font-weight:700; color:#F0F6FC; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>ENGINEERING SIGN-OFF: {esc(spec.get('project', {}).get('name', 'part'))}</h1>
      <div class="sub">Run: {esc(run_dir.name)} &nbsp;|&nbsp; Domain: {esc(spec.get('project', {}).get('domain', ''))} &nbsp;|&nbsp; Generated: {esc(_now_iso())}</div>
    </div>
    <div class="badge">{esc(overall)}</div>
  </div>

  <h2>Pipeline State Machine</h2>
  <table>
    <thead><tr><th>Stage</th><th>Status</th><th>Detail</th></tr></thead>
    <tbody>{''.join(stage_rows)}</tbody>
  </table>

  <h2>Stage 5 — Zero-Trust Metrology &amp; DfAM Analysis</h2>
  {dfam_summary}
  <table style="margin-top:12px">
    <thead><tr><th>Assertion ID</th><th>Result</th><th>Measured</th><th>Limit</th><th>Detail</th></tr></thead>
    <tbody>{''.join(metro_rows) or '<tr><td colspan="5">Not run</td></tr>'}</tbody>
  </table>

  <h2>Stage 6 — Slicer G-Code Forensic Pre-Flight Audit</h2>
  <table>
    <thead><tr><th>Assertion ID</th><th>Result</th><th>Measured</th><th>Limit</th></tr></thead>
    <tbody>{''.join(audit_rows) or '<tr><td colspan="4">No .3mf supplied — slicer_process_override.json &amp; DFAM_STRATEGY.json generated.</td></tr>'}</tbody>
  </table>
</div>
</body>
</html>
"""
    report_path = run_dir / "engineering_report.html"
    report_path.write_text(doc, encoding="utf-8")
    return report_path


def run_orchestrator(
    spec_path: Path,
    run_dir: Path,
    profile_path: Optional[Path] = None,
    views_dir: Optional[Path] = None,
    organic_stl: Optional[Path] = None,
    audit_3mf: Optional[Path] = None,
    skip_ai3d: bool = False,
    resume: bool = False,
    comfy_url: str = "http://127.0.0.1:8188",
    generate_fit_gauge: bool = False,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"

    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "created_utc": _now_iso(),
            "overall_status": "RUNNING",
            "stages": {},
        }

    def is_done(stage: str) -> bool:
        return resume and state["stages"].get(stage, {}).get("status") == "PASS"

    def mark(stage: str, status: str, detail: str = "", artifacts: Optional[Dict[str, str]] = None) -> None:
        state["stages"][stage] = {"status": status, "detail": detail, "artifacts": artifacts or {}}
        _save_state(state_path, state)

    # Stage 0: Schema Validation
    validated = validate_schemas(spec_path, profile_path)
    spec = validated["spec"]
    mark("stage0_schema_validation", "PASS", "SPEC.yaml & printer_profile.yaml validated against JSON Schema.")

    # Stage 1: Multi-View Clay Optics (if views_dir provided)
    views_out = run_dir / "stage1_views"
    if not is_done("stage1_views"):
        if views_dir is not None:
            def _find_view(stem: str) -> Optional[Path]:
                for ext in (".png", ".jpg", ".jpeg", ".webp"):
                    p = views_dir / f"{stem}{ext}"
                    if p.exists():
                        return p
                return None

            s1_args = ["--out-dir", str(views_out)]
            for key in ("front", "left", "back"):
                vp = _find_view(key)
                if vp is None:
                    mark("stage1_views", "FAIL", f"Missing required {key}.* image in {views_dir}")
                    state["overall_status"] = "HALTED"
                    _save_state(state_path, state)
                    render_html_report(run_dir, state, spec, None, None, None)
                    return state
                s1_args += [f"--{key}", str(vp)]
            right_p = _find_view("right")
            if right_p is not None:
                s1_args += ["--right", str(right_p)]
            else:
                s1_args += ["--mirror-left-to-right"]
            hero_p = _find_view("hero")
            if hero_p is not None:
                s1_args += ["--hero", str(hero_p)]

            res = _run_py("stage1_prepare_views.py", s1_args)
            if res.returncode != 0:
                mark("stage1_views", "FAIL", res.stderr.strip() or res.stdout.strip())
                state["overall_status"] = "HALTED"
                _save_state(state_path, state)
                render_html_report(run_dir, state, spec, None, None, None)
                return state
            mark("stage1_views", "PASS", "Gate 1 epipolar height drift verified <= 1.5%.", {"views_dir": str(views_out)})
        else:
            mark("stage1_views", "SKIPPED", "No --views-dir provided.")

    # Stage 2: Local 3-Engine AI-3D Ensemble
    ai3d_out = run_dir / "stage2_ai3d"
    if not is_done("stage2_ai3d"):
        if skip_ai3d or views_dir is None:
            mark("stage2_ai3d", "SKIPPED", "Skipped (--skip-ai3d or no multi-view input).")
        else:
            res = _run_py(
                "stage2_run_ensemble.py",
                [
                    "--views-dir", str(views_out),
                    "--out-dir", str(ai3d_out),
                    "--workflows-dir", str(REPO_ROOT / "workflows"),
                    "--comfy-url", comfy_url,
                ],
            )
            if res.returncode != 0:
                mark("stage2_ai3d", "FAIL", res.stderr.strip() or res.stdout.strip())
                state["overall_status"] = "HALTED"
                _save_state(state_path, state)
                render_html_report(run_dir, state, spec, None, None, None)
                return state
            mark("stage2_ai3d", "PASS", "3-Engine local ensemble completed with VRAM flushes.", {"out_dir": str(ai3d_out)})

    # If Stage 2 produced meshes and no explicit --organic-stl was given, select highest-fidelity candidate
    if organic_stl is None and (ai3d_out / "run_manifest.json").exists():
        manifest = json.loads((ai3d_out / "run_manifest.json").read_text(encoding="utf-8"))
        for eng in ("hi3d", "pixal3d", "hunyuan"):
            outs = manifest.get("outputs", {}).get(eng) or []
            if outs:
                cand = ai3d_out / outs[-1]
                if cand.exists():
                    organic_stl = cand
                    break

    # Stage 3: Mesh Conditioning
    conditioned_stl: Optional[Path] = None
    if organic_stl is not None:
        conditioned_stl = run_dir / "stage3_conditioned" / "organic_conditioned.stl"
        if not is_done("stage3_condition"):
            res = _run_py(
                "stage3_condition_mesh.py",
                ["--input", str(organic_stl), "--spec", str(spec_path), "--output", str(conditioned_stl)],
            )
            if res.returncode != 0:
                mark("stage3_condition", "FAIL", res.stderr.strip() or res.stdout.strip())
                state["overall_status"] = "HALTED"
                _save_state(state_path, state)
                render_html_report(run_dir, state, spec, None, None, None)
                return state
            mark("stage3_condition", "PASS", "Debris pruned, scale locked, Datum A seated.", {"stl": str(conditioned_stl)})
    else:
        mark("stage3_condition", "SKIPPED", "Pure analytical B-Rep/CSG hardware build (no organic mesh).")

    # Stage 4: Hybrid B-Rep / CSG Fusion
    cad_dir = run_dir / "stage4_cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    part_name = spec["project"]["name"]
    fused_stl = cad_dir / f"{part_name}_fused.stl"
    macro_path = cad_dir / f"{part_name}_hardware.FCMacro"
    if not is_done("stage4_cad_fusion"):
        s4_args = [
            "--spec", str(spec_path),
            "--output-stl", str(fused_stl),
            "--output-macro", str(macro_path),
        ]
        if conditioned_stl is not None and conditioned_stl.exists():
            hw = spec.get("hardware", {})
            plate_cfg = hw.get("mounting_plate", {})
            boss_cfg = hw.get("standoff_boss", {})
            auto_z_off = 0.0
            if plate_cfg.get("enabled", False) and boss_cfg.get("enabled", False):
                auto_z_off = (
                    float(plate_cfg.get("z_bottom_mm", 0.0))
                    + float(plate_cfg.get("thickness_mm", 0.0))
                    + float(boss_cfg.get("height_mm", 0.0))
                )
            s4_args += ["--organic-mesh", str(conditioned_stl), "--organic-z-offset", f"{auto_z_off:.4f}"]
        if profile_path is not None:
            s4_args += ["--printer-profile", str(profile_path)]
        res = _run_py("stage4_hybrid_cad_fusion.py", s4_args)
        if res.returncode != 0:
            mark("stage4_cad_fusion", "FAIL", res.stderr.strip() or res.stdout.strip())
            state["overall_status"] = "HALTED"
            _save_state(state_path, state)
            render_html_report(run_dir, state, spec, None, None, None)
            return state
        mark(
            "stage4_cad_fusion",
            "PASS",
            "Exported watertight STL & FreeCAD .FCMacro.",
            {"stl": str(fused_stl), "macro": str(macro_path)},
        )

    # Optional calibration fit gauge
    if generate_fit_gauge:
        gauge_stl = cad_dir / "fit_gauge_coupon.stl"
        _run_py("make_fit_gauge.py", ["--spec", str(spec_path), "--output", str(gauge_stl)])

    # Stage 5: Zero-Trust Independent Metrology & DfAM Wall/Overhang Verification
    metro_path = run_dir / "stage5_metrology" / "METROLOGY_REPORT.json"
    metrology: Optional[Dict[str, Any]] = None
    if not is_done("stage5_metrology"):
        res = _run_py(
            "stage5_verify_metrology.py",
            ["--stl", str(fused_stl), "--spec", str(spec_path), "--report", str(metro_path)],
        )
        if metro_path.exists():
            metrology = json.loads(metro_path.read_text(encoding="utf-8"))
        if res.returncode != 0:
            mark("stage5_metrology", "FAIL", f"{metrology['passed']}/{metrology['total']} passed" if metrology else res.stderr.strip())
            state["overall_status"] = "HALTED"
            _save_state(state_path, state)
            render_html_report(run_dir, state, spec, metrology, None, None)
            return state
        mark("stage5_metrology", "PASS", f"{metrology['passed']}/{metrology['total']} assertions PASSED.", {"report": str(metro_path)})
    elif metro_path.exists():
        metrology = json.loads(metro_path.read_text(encoding="utf-8"))

    # Stage 6: Last-Mile DfAM Strategy & Optional .3mf G-Code Audit
    s6_dir = run_dir / "stage6_slicer"
    dfam: Optional[Dict[str, Any]] = None
    slice_audit: Optional[Dict[str, Any]] = None
    if profile_path is not None and not is_done("stage6_dfam_audit"):
        s6_args = ["--stl", str(fused_stl), "--printer-profile", str(profile_path), "--out-dir", str(s6_dir)]
        if audit_3mf is not None:
            s6_args += ["--audit-3mf", str(audit_3mf)]
        res = _run_py("stage6_slice_and_audit.py", s6_args)
        if (s6_dir / "DFAM_STRATEGY.json").exists():
            dfam = json.loads((s6_dir / "DFAM_STRATEGY.json").read_text(encoding="utf-8"))
        if (s6_dir / "SLICE_AUDIT_REPORT.json").exists():
            slice_audit = json.loads((s6_dir / "SLICE_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        if res.returncode != 0:
            mark("stage6_dfam_audit", "FAIL", "Slicer pre-flight G-code audit FAILED — print blocked.")
            state["overall_status"] = "HALTED"
            _save_state(state_path, state)
            render_html_report(run_dir, state, spec, metrology, dfam, slice_audit)
            return state
        detail = (
            f"G-code audit {slice_audit['passed']}/{slice_audit['total']} PASSED."
            if slice_audit
            else "DfAM strategy & slicer overrides generated."
        )
        mark("stage6_dfam_audit", "PASS", detail, {"dir": str(s6_dir)})
    elif profile_path is None:
        mark("stage6_dfam_audit", "SKIPPED", "No --printer-profile provided.")

    state["overall_status"] = "CERTIFIED"
    _save_state(state_path, state)
    report_html = render_html_report(run_dir, state, spec, metrology, dfam, slice_audit)
    state["report_html"] = str(report_html)
    _save_state(state_path, state)
    return state


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-command resumable Image-to-CAD pipeline orchestrator (Stages 0-6).")
    ap.add_argument("--spec", required=True, help="Path to SPEC.yaml")
    ap.add_argument("--run-dir", required=True, help="Versioned run output directory (e.g., runs/v001_demo)")
    ap.add_argument("--printer-profile", default="", help="Optional path to printer_profile.yaml (enables Stage 4 comp + Stage 6 DfAM)")
    ap.add_argument("--views-dir", default="", help="Optional raw multi-view directory for Stage 1 & 2")
    ap.add_argument("--organic-stl", default="", help="Optional pre-generated organic mesh for Stage 3-6")
    ap.add_argument("--audit-3mf", default="", help="Optional sliced .3mf archive for Stage 6 G-code pre-flight audit")
    ap.add_argument("--skip-ai3d", action="store_true", help="Skip Stage 2 local ComfyUI inference")
    ap.add_argument("--resume", action="store_true", help="Resume from existing state.json, skipping PASS stages")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188", help="Local ComfyUI server URL")
    ap.add_argument("--generate-fit-gauge", action="store_true", help="Also export calibration fit_gauge_coupon.stl")
    args = ap.parse_args()

    state = run_orchestrator(
        spec_path=Path(args.spec).resolve(),
        run_dir=Path(args.run_dir).resolve(),
        profile_path=Path(args.printer_profile).resolve() if args.printer_profile else None,
        views_dir=Path(args.views_dir).resolve() if args.views_dir else None,
        organic_stl=Path(args.organic_stl).resolve() if args.organic_stl else None,
        audit_3mf=Path(args.audit_3mf).resolve() if args.audit_3mf else None,
        skip_ai3d=args.skip_ai3d,
        resume=args.resume,
        comfy_url=args.comfy_url,
        generate_fit_gauge=args.generate_fit_gauge,
    )
    print(f"[Orchestrator] Overall Status: {state['overall_status']} | Report: {state.get('report_html', 'generated')}")
    return 0 if state["overall_status"] == "CERTIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
