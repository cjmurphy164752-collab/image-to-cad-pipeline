# AGENTS.md — Universal Image-to-CAD Engineering Governance

> **Scope:** Applies to every AI coding agent, CAD automation session, and hardware engineer executing this pipeline for any 3D-printable, CNC-machined, or molded part.

---

## Core Philosophy

Visual approximation is **not** engineering. This pipeline enforces an ASME Y14.5-inspired separation of concerns:

1. **Frontier LLM Reasoning (`prompts/01_*`)** produces a schema-validated `SPEC.yaml` before a single polygon is generated.
2. **Calibrated Clay Multi-View Optics (`prompts/02_*`, Stage 1)** eliminate specular highlights, dark shadows, and perspective distortion before neural 3D inference sees a single pixel.
3. **Local GPU 3-Engine AI-3D Ensemble (Stage 2)** reconstructs sculptural/organic topology cleanly on local hardware (zero cloud lock-in, zero proprietary IP sent to third-party 3D APIs).
4. **Analytical Parametric B-Rep / CSG (Stage 4)** owns 100% of functional interfaces (mounting plates, holes, countersinks, dowels, shafts, bearing seats, datums).
5. **Zero-Trust Metrology & Visual Diffing (Stage 5)** independently slices and measures exported triangles and blocks release until **100% of hard assertions pass**.

---

## The 8 Non-Negotiable Engineering Laws

1. **Zero Hardcoded Dimensions:** Every script reads dimensions, tolerances, and datums from `SPEC.yaml` (validated against `schemas/spec_schema.json`). Hardcoded magic numbers fail code review.
2. **Strict Domain Lock:**
   - **AI-3D Engine** = organic sculpture, lattices, variable ribs, ergonomic surfaces ONLY.
   - **Analytical CAD (`manifold3d` / FreeCAD / CadQuery)** = datums, flat plates, holes, countersinks, dowels, threads, mating clearances ONLY.
   - **Transition Zones** = generous smooth fillets (`>= 3.0 mm`) bridging organic walls to precision hardware with `>= 1.5 mm` root embedment (zero coplanar Boolean seams!).
3. **Clay-Before-3D Rule:** Raw glossy, dark-on-dark, or cluttered concept renders are **never** fed directly into Stage 2. All inputs must pass Stage 1 clay normalization + Gate 1 epipolar drift validation (`<= 1.5%`).
4. **Process-Decoupled Nominal CAD:** `SPEC.yaml` stores **true nominal CAD dimensions forever**. Printer-specific XY shrinkage, hole expansion, peg clearance, and elephant's-foot compensation live exclusively in `printer_profile.yaml` and are applied only at manufacturing export.
5. **Isolated Runtimes & VRAM Hygiene:** Keep `env_cad` (pure geometry/metrology) strictly isolated from `env_ai3d` (ComfyUI + PyTorch CUDA). Always flush GPU VRAM (`POST /free`) between ensemble models and log seeds + checkpoint filenames in `run_manifest.json`.
6. **Zero-Trust Verification Gate:** No agent may claim a part is "ready", "verified", or "final" until:
   - `METROLOGY_REPORT.json` records `status == "PASS"` with `0` failed assertions.
   - `VISUAL_DIFF_SHEET.png` and multi-view renders have been visually inspected.
   - `pytest tests/test_metrology_fault_injection.py` passes (proving the metrology inspector catches injected defects).
7. **Immutable Versioned Runs:** Never overwrite a previously passing build. Write every candidate to `projects/<name>/runs/vNNN_<engine>_<tag>/` and promote to `release/` only after passing all gates with zero regressions.
8. **3-Strike Circuit Breaker:** If any gate fails 3 consecutive iterations with `< 2%` metric gain, **halt immediately**, emit a structured root-cause diagnosis referencing exact failure metrics, and ask for human direction — never blindly thrash parameters.

---

## Security & Secret Hygiene Law

- Never hardcode API keys, HuggingFace tokens, printer serials, IP addresses, emails, or personal absolute paths into any script, YAML, JSON, or Markdown file.
- Run `python scripts/security_audit.py --root .` before committing or publishing any artifact.
