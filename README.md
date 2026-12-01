<p align="center">
  <img src="assets/hero_banner.jpg" alt="Image to CAD Pipeline Hero Banner" width="100%" />
</p>

<h1 align="center">IMAGE → CAD PIPELINE</h1>

<p align="center">
  <strong>End-to-End 2D Image-to-CAD Engineering Framework</strong><br/>
  <em>Frontier LLM Specification · Calibrated Multi-View Clay Optics · Local 3-Engine AI-3D Ensemble · Parametric B-Rep / CSG Fusion · Zero-Trust Metrology &amp; G-Code Pre-Flight Audit</em>
</p>

<p align="center">
  <a href=".github/workflows/ci.yml">
    <img src="https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions CI" />
  </a>
  <img src="https://img.shields.io/badge/License-MIT-00D4FF?style=for-the-badge" alt="MIT License" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Inference-100%25%20Local%20GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="100% Local GPU" />
  <img src="https://img.shields.io/badge/Verification-Zero--Trust%20Metrology%20%2B%20G--Code-2EA043?style=for-the-badge" alt="Zero-Trust Metrology" />
  <img src="https://img.shields.io/badge/Security-Zero--Leak%20Audited-F5A623?style=for-the-badge" alt="Zero-Leak Audited" />
</p>

---

## Why This Pipeline Exists

Naive *single-image → 3D mesh* tools produce pretty previews that **fail in physical manufacturing**: perspective warp bloats front geometry, glossy highlights turn into phantom bumps, bolt holes drift out of tolerance, wafer-thin walls collapse, neural meshes crash CAD Booleans, and silent slicer fallbacks turn a certified STL into mid-air spaghetti.

**`image-to-cad-pipeline`** solves this end-to-end by combining **Frontier LLM engineering governance**, **calibrated multi-view clay optics**, a **local 3-engine open-weight AI-3D ensemble**, **exact analytical B-Rep / CSG hardware fusion**, **zero-trust STL + wall-thickness metrology**, and **Stage 6 `.3mf` / G-code forensic pre-flight auditing** — orchestrated by a single resumable runner (`scripts/run_pipeline.py`) and generalized for **any** hardware, robotics, industrial design, or 3D-printing project.

<p align="center">
  <img src="assets/pipeline_overlay.jpg" alt="Image-to-CAD Workflow Overlay" width="100%" />
</p>

---

## End-to-End Architecture

```mermaid
flowchart TD
    S0["00 · Frontier LLM & Schema Gate\nBrief / Sketch -> SPEC.yaml + printer_profile.yaml (JSON Schema)"]
    S1["01 · Multi-View Clay Optics\n4x Orthographic Clay Views + 3/4 Hero (Matte #B8B8B8 on #FFFFFF)"]
    G1{"Gate 1: Optical Audit\nEpipolar Height Drift <= 1.5%"}
    S2["02 · Local GPU 3-Engine AI-3D Ensemble\nPixal3D-MV (1536^3) + Hunyuan3D-2mv (384^3) + Hi3D v1.0 (1024^3)"]
    S3["03 · Mesh Conditioning & Datum Align\nDebris Prune + Scale Lock + Datum A Seat + C1 X=0 Mirror"]
    S4["04 · Hybrid B-Rep / CSG Fusion\nExact Mounting Plates, Countersinks, Dowels & Process Compensation"]
    S5["05 · Zero-Trust Metrology & DfAM\nManifold + Datum Flatness + Symmetry + Ray-Cast Wall Thickness + Overhangs"]
    S6["06 · Last-Mile DfAM & .3mf G-Code Pre-Flight Audit\nAdaptive Decimation + Slicer Overrides + SLICE_01..06 Anti-Spaghetti Gate"]
    G2{"All Stage 5 & 6 Assertions PASS?"}
    REL["Certified Manufacturing Release\nWatertight .STL + .FCMacro (.STEP) + Fit Gauge + engineering_report.html"]

    S0 --> S1 --> G1
    G1 -- "Fail: Re-align Views" --> S1
    G1 -- "Pass" --> S2 --> S3 --> S4 --> S5 --> S6 --> G2
    G2 -- "Fail (Max 3 Retries -> Halt)" --> S3
    G2 -- "CERTIFIED" --> REL
```

### The Core Rule: Strict Domain Separation

| Domain | Owned By | Responsibilities |
| :--- | :--- | :--- |
| **Organic / Sculptural Form** | **Local 3-Engine AI-3D Ensemble** | Complex curved surfaces, generative lattices, ergonomic grips, variable ribbing, sharp cutouts |
| **Functional Precision Interfaces** | **Analytical CSG / B-Rep (`manifold3d` + FreeCAD)** | Flat datum planes, bolt patterns, countersinks, precision dowel pins, bearing seats, clearances |
| **Printer / Material Physics** | **`printer_profile.yaml` + Fit Gauge** | Thermal shrinkage, hole/pin XY compensation, elephant's-foot chamfer — **never hardcoded into `SPEC.yaml`** |

---

## Local AI-3D Ensemble & Background Matting Stack (100% Open Weights, Zero Cloud Lock-In)

All 8 default checkpoints (~20.3 GB total) download directly from public HuggingFace repositories with **zero API keys or tokens required**:

| Stage / Engine | Model | Resolution | VRAM | Best Role |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Matting)** | **BiRefNet Lite ONNX** *(MIT, CPU/CUDA)* | `1024×1024` | ~1.0 GB | Local zero-halo background removal for real-world photos on cluttered backdrops |
| **Engine A (Primary)** | **Pixal3D Multi-View** *(TRELLIS.2 O-Voxel)* | `512³ → 1536³` | ~14.5 GB | Sharp multi-view sculptural topology, thin ribs, crisp lattice apertures |
| **Engine B (Refiner)** | **Hi3D v1.0** *(SPARC3D Mesh Refiner)* | `1024³` | ~9.5 GB | High-frequency geometric detail sharpening from any base mesh + hero view |
| **Engine C (Baseline)** | **Hunyuan3D-2mv Turbo** *(4-View DiT)* | `384³` Surface Net | ~11.0 GB | Ultra-fast (~15s) 4-view topological cross-check & clean solid-shell baseline |

> **Hardware Target:** Designed for a single **16–24 GB CUDA GPU** (e.g., RTX 3090 / 4090 / 5090). `scripts/stage2_run_ensemble.py` explicitly flushes GPU VRAM (`POST /free`) between engines so all three run sequentially without OOM errors. Stage 1 BiRefNet ONNX matting runs cleanly on **either CPU or CUDA**.

### Model Checkpoints & Direct HuggingFace Links

Binary `.safetensors` and `.onnx` weights are fetched from their upstream HuggingFace repositories rather than committed to Git (GitHub enforces a 100 MB per-file limit, and each upstream model retains its own license). Run [`scripts/download_models.py`](scripts/download_models.py) to fetch them automatically, or download individual files directly:

| Stage / Engine | Checkpoint File | Size | `models/` Subfolder | Direct Source |
| :--- | :--- | ---: | :--- | :--- |
| **Stage 1** (Matting Default) | `birefnet_lite.onnx` | 224 MB | `matting/` | [HuggingFace (onnx-community/BiRefNet_lite-ONNX)](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx) |
| **Stage 1** (Matting HQ, opt.) | `birefnet_general.onnx` | 973 MB | `matting/` | [HuggingFace (onnx-community/BiRefNet-ONNX)](https://huggingface.co/onnx-community/BiRefNet-ONNX/resolve/main/onnx/model.onnx) |
| **Engine A** (Pixal3D) | `pixal3d_multiview_int8_convrot.safetensors` | 5.59 GB | `diffusion_models/` | [HuggingFace (Comfy-Org/Pixal3D)](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors) |
| **Engine A** (Pixal3D) | `dino_v3_L_naf_fp32.safetensors` | 1.22 GB | `clip_vision/` | [HuggingFace (Comfy-Org/Pixal3D)](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors) |
| **Engine A** (Pixal3D) | `trellis_2_shape_vae_bf16.safetensors` | 1.10 GB | `vae/` | [HuggingFace (Comfy-Org/Pixal3D)](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors) |
| **Engine B** (Hi3D v1.0) | `hi3d_v1_int8.safetensors` | 4.32 GB | `checkpoints/` | [HuggingFace (Aero-Ex/ComfyUI-Hi3D)](https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/checkpoints/hi3d_v1_int8.safetensors) |
| **Engine B** (Hi3D v1.0) | `dinov2-large.safetensors` | 1.22 GB | `clip_vision/` | [HuggingFace (Aero-Ex/ComfyUI-Hi3D)](https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/clip_vision/dinov2-large.safetensors) |
| **Engine B** (Hi3D v1.0) | `clip-vit-large-patch14.safetensors` | 1.71 GB | `clip_vision/` | [HuggingFace (Aero-Ex/ComfyUI-Hi3D)](https://huggingface.co/Aero-Ex/ComfyUI-Hi3D/resolve/main/clip_vision/clip-vit-large-patch14.safetensors) |
| **Engine C** (HY3D-2mv) | `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors` | 4.93 GB | `checkpoints/` | [HuggingFace (Comfy-Org/Hunyuan-3D-2.0)](https://huggingface.co/Comfy-Org/Hunyuan-3D-2.0/resolve/main/split_files/hunyuan3d-dit-v2-mv-turbo_fp16.safetensors) |

---

## Quickstart

### 1. Create an Isolated CAD / Metrology Environment (`env_cad`)

Keep your geometry & metrology environment completely separate from ComfyUI / PyTorch CUDA packages:

```bash
python -m venv env_cad
# Linux / macOS:
source env_cad/bin/activate
# Windows PowerShell:
.\env_cad\Scripts\Activate.ps1

pip install -r requirements.txt
# Optional — enables local BiRefNet ONNX background matting in Stage 1:
pip install onnxruntime
```

Verify the entire verification & fault-injection test suite passes out of the box:

```bash
pytest -v
python scripts/security_audit.py --root .
```

### 2. Download Local AI-3D & Matting Model Weights (Optional for Pure Mechanical CAD)

Point `--models-dir` at your local ComfyUI `models/` folder (or set `AI3D_MODELS_DIR`):

```bash
# Preview sizes & destinations without downloading:
python scripts/download_models.py --models-dir /path/to/ComfyUI/models --dry-run

# Fast 8-stream resumable download of BiRefNet Lite matting + all 3 AI-3D engines (~20.3 GB):
python scripts/download_models.py --models-dir /path/to/ComfyUI/models --engine all

# Or download ONLY the 224 MB local BiRefNet Lite matting model (or --engine matting_hq for 973 MB):
python scripts/download_models.py --models-dir /path/to/ComfyUI/models --engine matting
```

Required ComfyUI custom nodes for headless Stage 2 inference:
- ComfyUI core (with native `Pixal3D` / `TRELLIS.2` / `Hunyuan3D` nodes)
- `ComfyUI-Hi3D` (for Engine B `1024³` SPARC3D refinement)

---

## Step-by-Step Pipeline Walkthrough

### Stage 0 — Frontier LLM Specification (`prompts/01_frontier_llm_spec_extraction.md`)
1. Copy [`templates/SPEC.example.yaml`](templates/SPEC.example.yaml) to `projects/<your_part>/SPEC.yaml`.
2. Use the copy-pasteable prompts in [`prompts/01_frontier_llm_spec_extraction.md`](prompts/01_frontier_llm_spec_extraction.md) with any frontier LLM to extract your exact ASME 3-2-1 datums, mating tolerances, material creep limits, and FMEA checklist.

### Stage 1 — Multi-View Clay Conditioning, Local BiRefNet Matting & Gate 1 (`prompts/02_image_generation_multiview.md`)
1. Generate 4 orthographic matte-gray clay views (`front`, `left`, `back`, `right`) plus a `3/4` hero image (or capture real-world photos — `--bg-mode birefnet` strips cluttered backgrounds locally via BiRefNet ONNX).
2. Extract clean foreground masks, emit zero-halo `1024×1024` premultiplied RGBA inputs for Pixal3D-MV, and run Gate 1 epipolar height-drift validation:

```bash
python scripts/stage1_prepare_views.py \
  --front    projects/my_part/raw/front.png \
  --left     projects/my_part/raw/left.png \
  --back     projects/my_part/raw/back.png \
  --mirror-left-to-right \
  --hero     projects/my_part/raw/hero.png \
  --bg-mode  auto \
  --bg-model /path/to/ComfyUI/models/matting/birefnet_lite.onnx \
  --out-dir  projects/my_part/views_prepared
```

### Stage 2 — Run Local 3-Engine AI-3D Ensemble (`scripts/stage2_run_ensemble.py`)
Start ComfyUI locally on `127.0.0.1:8188`, then execute all three engines with automatic VRAM flushes:

```bash
python scripts/stage2_run_ensemble.py \
  --views-dir projects/my_part/views_prepared \
  --out-dir   projects/my_part/runs/v001_ensemble \
  --engines   pixal3d hunyuan hi3d \
  --seed      42
```

### Stage 3 — Mesh Conditioning & Datum Alignment (`scripts/stage3_condition_mesh.py`)
Prune stray floating debris, lock physical height to `SPEC.yaml`, seat onto Datum A, and enforce exact `X = 0` bilateral mirror symmetry (when enabled):

```bash
python scripts/stage3_condition_mesh.py \
  --input  projects/my_part/runs/v001_ensemble/hi3d_refined_1024.glb \
  --spec   projects/my_part/SPEC.yaml \
  --output projects/my_part/runs/v001_ensemble/conditioned.stl
```

### Stage 4 — Hybrid Analytical CSG / B-Rep Hardware Fusion (`scripts/stage4_hybrid_cad_fusion.py`)
Fuse `192`-segment analytical mounting plates, countersunk bolt patterns, standoff bosses, and solid-core dowel pins onto the conditioned mesh (or omit `--organic-mesh` for pure mechanical CAD):

```bash
python scripts/stage4_hybrid_cad_fusion.py \
  --spec            projects/my_part/SPEC.yaml \
  --organic-mesh    projects/my_part/runs/v001_ensemble/conditioned.stl \
  --printer-profile templates/printer_profile.example.yaml \
  --output-stl      projects/my_part/runs/v001_ensemble/part_final.stl \
  --output-macro    projects/my_part/runs/v001_ensemble/hardware_exact.FCMacro
```

### Stage 5 — Zero-Trust Metrology, Ray-Cast DfAM & Visual Diff
1. **Independent STL Metrology + Pure-NumPy Ray-Cast Wall Thickness & Overhangs:**
   Verifies watertight manifoldness, connected components, envelope fit, Datum A flatness, bilateral Hausdorff symmetry, solid-core dowel probes, **5th-percentile Möller–Trumbore inward ray-cast wall thickness (`DFAM_01_MIN_WALL_THICKNESS`)**, and non-bed overhang percentages:
   ```bash
   python scripts/stage5_verify_metrology.py \
     --stl    projects/my_part/runs/v001_ensemble/part_final.stl \
     --spec   projects/my_part/SPEC.yaml \
     --report projects/my_part/runs/v001_ensemble/METROLOGY_REPORT.json
   ```
2. **4-Tier Visual Diff & Hostile VLM Audit ([`prompts/03_visual_audit_and_critique.md`](prompts/03_visual_audit_and_critique.md)):**
   ```bash
   python scripts/stage5_visual_diff.py \
     --ref projects/my_part/views_prepared/hunyuan/view_front.png \
     --cad projects/my_part/runs/v001_ensemble/render_front.png \
     --out-sheet projects/my_part/runs/v001_ensemble/VISUAL_DIFF_SHEET.png
   ```
3. **12-Minute Physical Tolerance Fit Gauge:**
   ```bash
   python scripts/make_fit_gauge.py \
     --spec   projects/my_part/SPEC.yaml \
     --output projects/my_part/runs/v001_ensemble/print_fit_gauge.stl
   ```

### Stage 6 — Last-Mile DfAM Prep & `.3mf` / G-Code Pre-Flight Audit (`scripts/stage6_slice_and_audit.py`)
Bridges the gap between a certified `.stl` and a defect-free physical print by preventing silent slicer fallbacks (e.g., Grid infill nozzle crashes, missing tree supports on overhangs, reverted layer heights, or disabled G2/G3 arcs):
1. **Adaptive Mesh Decimation:** Automatically simplifies bloated high-poly neural meshes above `max_slicer_triangles` while preserving manifold integrity.
2. **Universal Slicer Overrides (`slicer_process_override.json` + `DFAM_STRATEGY.json`):** Derives non-crossing infill (`gyroid`), tree supports (when overhang area/angle crosses threshold), brim width, outer wall speed, and arc fitting directly from `printer_profile.yaml` and overhang geometry.
3. **Zero-Trust `.3mf` Forensic Gate (`SLICE_01..SLICE_06`):** Inspects the sliced `.3mf` archive's embedded configuration AND actual `plate_*.gcode` toolpaths (`; FEATURE: Support`, `; FEATURE: Brim`, `G2/G3` arcs, infill pattern, layer height) — hard-blocking print release if any check fails:
   ```bash
   python scripts/stage6_slice_and_audit.py \
     --stl             projects/my_part/runs/v001_ensemble/part_final.stl \
     --printer-profile templates/printer_profile.example.yaml \
     --audit-3mf       projects/my_part/runs/v001_ensemble/part_sliced.3mf \
     --out-dir         projects/my_part/runs/v001_ensemble/stage6_slicer
   ```

### Single-Command Resumable Orchestrator (`scripts/run_pipeline.py`)
Execute **Stages 0 → 6** in one command with persistent `state.json` checkpointing (`--resume`) and a self-contained Swiss/DIN `engineering_report.html` sign-off sheet:

```bash
python scripts/run_pipeline.py \
  --spec            templates/SPEC.example.yaml \
  --printer-profile templates/printer_profile.example.yaml \
  --organic-stl     projects/my_part/runs/v001_ensemble/hi3d_refined_1024.glb \
  --run-dir         projects/my_part/runs/v001_release \
  --generate-fit-gauge \
  --resume
```

---

## Engineering FMEA — Failure Modes Solved by Design

| Production Failure Mode | How Naive Pipelines Break | Built-In Countermeasure |
| :--- | :--- | :--- |
| **Glossy / Dark-on-Dark Collapse** | AI interprets specular reflections as bumps & dark shadows as cutouts | Stage 1 matte `#B8B8B8` clay protocol on `#FFFFFF` studio backdrop |
| **Cross-View Hallucination** | Front view has 2 cutouts, side view shifts height by 10% | Gate 1 epipolar height-drift validator (`<= 1.5%`) + deterministic left→right mirroring |
| **Silhouette IoU Gaming** | A solid blob scores `0.95` outer IoU while plugging all internal holes | `stage5_visual_diff.py` scores **Outer Silhouette IoU + Internal Aperture IoU + Edge F1** |
| **Neural Triangle-Soup Boolean Crashes** | Raw AI meshes fail OCCT/FreeCAD Booleans on slivers & coplanar seams | `manifold3d` exact CSG union with intentional root embedment + companion `.FCMacro` B-Rep |
| **Unprintable Thin Walls & Cantilevers** | Watertight meshes hide wafer-thin (`< 1 mm`) shells & steep unsupported ceilings | Pure-NumPy Möller–Trumbore ray-cast `DFAM_01_MIN_WALL_THICKNESS` + overhang analyzer in Stage 5 |
| **Silent Slicer Fallbacks ("Spaghetti")** | Slicer silently reverts to Grid infill, drops Supports/Brim, or resets layer height | Stage 6 `.3mf` + G-code forensic gate (`SLICE_01..06`) blocks print release before heating the bed |
| **Hardcoded Printer Shrinkage Hacks** | Tweaking CAD holes ruins nominal dimensions across printers/filaments | Strict split between immutable `SPEC.yaml` and `printer_profile.yaml` + `print_fit_gauge.stl` |
| **Silent Metrology Bugs** | Broken verification script reports false `PASS` | `tests/` injects 7+ synthetic CAD & `.3mf` faults on every push via GitHub Actions CI |

---

## Repository Structure

```text
image-to-cad-pipeline/
├── .github/workflows/
│   └── ci.yml                             # Automated CI: security audit, schema checks & pytest suite
├── AGENTS.md                              # Universal AI agent SOP, 8 engineering laws & circuit breakers
├── README.md                              # Architecture guide, visual overlays & quickstart
├── SECURITY.md                            # Local-first privacy & zero-leak audit policy
├── requirements.txt                       # Isolated geometry, CSG & metrology dependencies
├── assets/
│   ├── hero_banner.jpg                    # Flagship repository hero banner
│   └── pipeline_overlay.jpg               # Visual workflow infographic
├── prompts/
│   ├── 01_frontier_llm_spec_extraction.md # Concept -> SPEC.yaml, ASME datums & FMEA prompts
│   ├── 02_image_generation_multiview.md   # Calibrated 4-view clay optics & negative prompts
│   └── 03_visual_audit_and_critique.md    # Hostile VLM visual diff & ensemble selection prompts
├── schemas/
│   ├── spec_schema.json                   # Strict JSON Schema for SPEC.yaml
│   └── printer_profile_schema.json        # Strict JSON Schema for printer_profile.yaml (incl. Stage 6)
├── templates/
│   ├── SPEC.example.yaml                  # Generic aerospace/robotics hybrid bracket example
│   └── printer_profile.example.yaml       # Generic CoreXY 0.4 mm FDM compensation & slicer profile
├── workflows/
│   ├── wf_pixal3d_mv_1536.json            # Pixal3D Multi-View (TRELLIS.2 O-Voxel 512³ -> 1536³)
│   ├── wf_hi3d_refine.json                # Hi3D v1.0 (SPARC3D 1024³ Mesh Refiner)
│   └── wf_hunyuan3d_2mv.json              # Hunyuan3D-2mv Turbo (4-View DiT 384³)
├── scripts/
│   ├── run_pipeline.py                    # Single-command resumable Stages 0-6 orchestrator + HTML report
│   ├── download_models.py                 # 8-stream resumable HuggingFace model downloader
│   ├── stage1_prepare_views.py            # Alpha cleanup, RGBA premultiply & Gate 1 drift check
│   ├── stage2_run_ensemble.py             # Local ComfyUI 3-engine orchestrator + VRAM flushing
│   ├── stage3_condition_mesh.py           # Debris prune, scale lock, datum align & X=0 mirror
│   ├── stage4_hybrid_cad_fusion.py        # 192-seg analytical CSG + FreeCAD .FCMacro export
│   ├── stage5_verify_metrology.py         # Zero-trust STL metrology + ray-cast wall/overhang DfAM
│   ├── stage5_visual_diff.py              # Silhouette IoU, Aperture IoU & Edge F1 diff sheet
│   ├── stage6_slice_and_audit.py          # Adaptive decimation, slicer overrides & .3mf G-code audit
│   ├── make_fit_gauge.py                  # 12-minute physical clearance calibration coupon
│   └── security_audit.py                  # Automated zero-leak secret & path scanner
└── tests/
    ├── test_metrology_fault_injection.py  # Adversarial pytest suite testing Stage 5 metrology
    └── test_stage6_and_orchestrator.py    # Thin-wall, cantilever, anti-spaghetti .3mf & orchestrator tests
```

---

## Security & Privacy

This repository contains **zero API keys, zero authentication tokens, zero private endpoints, and zero personal paths**. Run the built-in static audit before every commit or fork release:

```bash
python scripts/security_audit.py --root .
```

See [SECURITY.md](SECURITY.md) for the full zero-leak policy.

---

## License

Released under the [MIT License](LICENSE).
