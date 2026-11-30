<p align="center">
  <img src="assets/hero_banner.jpg" alt="Image to CAD Pipeline Hero Banner" width="100%" />
</p>

<h1 align="center">IMAGE → CAD PIPELINE</h1>

<p align="center">
  <strong>End-to-End 2D Image-to-CAD Engineering Framework</strong><br/>
  <em>Frontier LLM Specification · Calibrated Multi-View Clay Optics · Local 3-Engine AI-3D Ensemble · Parametric B-Rep / CSG Fusion · Zero-Trust Metrology</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-00D4FF?style=for-the-badge" alt="MIT License" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Inference-100%25%20Local%20GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="100% Local GPU" />
  <img src="https://img.shields.io/badge/Verification-Zero--Trust%20Metrology-2EA043?style=for-the-badge" alt="Zero-Trust Metrology" />
  <img src="https://img.shields.io/badge/Security-Zero--Leak%20Audited-F5A623?style=for-the-badge" alt="Zero-Leak Audited" />
</p>

---

## Why This Pipeline Exists

Naive *single-image → 3D mesh* tools produce pretty previews that **fail in physical manufacturing**: perspective warp bloats front geometry, glossy highlights turn into phantom bumps, bolt holes drift out of tolerance, and neural meshes crash CAD Booleans.

**`image-to-cad-pipeline`** solves this by combining **Frontier LLM engineering governance**, **calibrated multi-view clay optics**, a **local 3-engine open-weight AI-3D ensemble**, and **exact analytical B-Rep / CSG hardware fusion** gated by **independent zero-trust metrology** — generalized for **any** hardware, robotics, industrial design, or 3D-printing project.

<p align="center">
  <img src="assets/pipeline_overlay.jpg" alt="6-Stage Image-to-CAD Workflow Overlay" width="100%" />
</p>

---

## End-to-End Architecture

```mermaid
flowchart TD
    S0["01 · Frontier LLM Prompting\nBrief / Sketch -> SPEC.yaml + ASME 3-2-1 Datums + FMEA"]
    S1["02 · Multi-View Clay Optics\n4x Orthographic Clay Views + 3/4 Hero (Matte #B8B8B8 on #FFFFFF)"]
    G1{"Gate 1: Optical Audit\nEpipolar Height Drift <= 1.5%"}
    S2["03 · Local GPU 3-Engine AI-3D Ensemble\nPixal3D-MV (1536^3) + Hunyuan3D-2mv (384^3) + Hi3D v1.0 (1024^3)"]
    S3["04 · Mesh Conditioning & Datum Align\nDebris Prune + Scale Lock + Datum A Seat + C1 X=0 Mirror"]
    S4["05 · Hybrid B-Rep / CSG Fusion\nExact Mounting Plates, Countersinks, Dowels & Process Compensation"]
    S5["06 · Zero-Trust Metrology & Visual Diff\nManifold Check + Datum Flatness + Symmetry + Silhouette/Hole IoU"]
    G2{"All Assertions PASS?"}
    REL["Manufacturing Release Package\nWatertight .STL + FreeCAD .FCMacro (.STEP) + Fit Gauge + Metrology Report"]

    S0 --> S1 --> G1
    G1 -- "Fail: Re-align Views" --> S1
    G1 -- "Pass" --> S2 --> S3 --> S4 --> S5 --> G2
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

## Local 3-Engine AI-3D Ensemble (100% Open Weights, Zero Cloud Lock-In)

All 7 checkpoints (~20 GB total) download directly from public HuggingFace repositories with **zero API keys or tokens required**:

| Engine | Model | Resolution | VRAM | Best Role |
| :--- | :--- | :--- | :--- | :--- |
| **Engine A (Primary)** | **Pixal3D Multi-View** *(TRELLIS.2 O-Voxel)* | `512³ → 1536³` | ~14.5 GB | Sharp multi-view sculptural topology, thin ribs, crisp lattice apertures |
| **Engine B (Refiner)** | **Hi3D v1.0** *(SPARC3D Mesh Refiner)* | `1024³` | ~9.5 GB | High-frequency geometric detail sharpening from any base mesh + hero view |
| **Engine C (Baseline)** | **Hunyuan3D-2mv Turbo** *(4-View DiT)* | `384³` Surface Net | ~11.0 GB | Ultra-fast (~15s) 4-view topological cross-check & clean solid-shell baseline |

> **Hardware Target:** Designed for a single **16–24 GB CUDA GPU** (e.g., RTX 3090 / 4090 / 5090). `scripts/stage2_run_ensemble.py` explicitly flushes GPU VRAM (`POST /free`) between engines so all three run sequentially without OOM errors.

### Model Checkpoints & Direct HuggingFace Links

Binary `.safetensors` weights (**20.1 GB** total) are intentionally fetched from their upstream HuggingFace repositories rather than committed to Git (GitHub enforces a 100 MB per-file limit, and each upstream model retains its own license). Run [`scripts/download_models.py`](scripts/download_models.py) to fetch all 7 automatically, or download individual files directly:

| Engine | Checkpoint File | Size | ComfyUI `models/` Subfolder | Direct Source |
| :--- | :--- | ---: | :--- | :--- |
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
```

Verify the entire verification & fault-injection test suite passes out of the box:

```bash
pytest -v
python scripts/security_audit.py --root .
```

### 2. Download Local AI-3D Model Weights (Optional for Pure Mechanical CAD)

Point `--models-dir` at your local ComfyUI `models/` folder (or set `AI3D_MODELS_DIR`):

```bash
# Preview sizes & destinations without downloading:
python scripts/download_models.py --models-dir /path/to/ComfyUI/models --dry-run

# Fast 8-stream resumable download of all 7 checkpoints (~20 GB):
python scripts/download_models.py --models-dir /path/to/ComfyUI/models --engine all
```

Required ComfyUI custom nodes for headless Stage 2 inference:
- ComfyUI core (with native `Pixal3D` / `TRELLIS.2` / `Hunyuan3D` nodes)
- `ComfyUI-Hi3D` (for Engine B `1024³` SPARC3D refinement)

---

## Step-by-Step Pipeline Walkthrough

### Stage 0 — Frontier LLM Specification (`prompts/01_frontier_llm_spec_extraction.md`)
1. Copy [`templates/SPEC.example.yaml`](templates/SPEC.example.yaml) to `projects/<your_part>/SPEC.yaml`.
2. Use the copy-pasteable prompts in [`prompts/01_frontier_llm_spec_extraction.md`](prompts/01_frontier_llm_spec_extraction.md) with any frontier LLM to extract your exact ASME 3-2-1 datums, mating tolerances, material creep limits, and FMEA checklist.

### Stage 1 — Multi-View Clay Image Generation & Gate 1 (`prompts/02_image_generation_multiview.md`)
1. Generate 4 orthographic matte-gray clay views (`front`, `left`, `back`, `right`) plus a `3/4` white-background hero image following [`prompts/02_image_generation_multiview.md`](prompts/02_image_generation_multiview.md).
2. Normalize backgrounds, emit zero-halo `1024×1024` premultiplied RGBA inputs for Pixal3D-MV, and run Gate 1 epipolar height-drift validation:

```bash
python scripts/stage1_prepare_views.py \
  --front  projects/my_part/raw/front.png \
  --left   projects/my_part/raw/left.png \
  --back   projects/my_part/raw/back.png \
  --mirror-left-to-right \
  --hero   projects/my_part/raw/hero.png \
  --out-dir projects/my_part/views_prepared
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

### Stage 5 — Zero-Trust Metrology, Visual Diff & Physical Fit Coupon
1. **Independent STL Metrology:**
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

---

## Engineering FMEA — Failure Modes Solved by Design

| Production Failure Mode | How Naive Pipelines Break | Built-In Countermeasure |
| :--- | :--- | :--- |
| **Glossy / Dark-on-Dark Collapse** | AI interprets specular reflections as bumps & dark shadows as cutouts | Stage 1 matte `#B8B8B8` clay protocol on `#FFFFFF` studio backdrop |
| **Cross-View Hallucination** | Front view has 2 cutouts, side view shifts height by 10% | Gate 1 epipolar height-drift validator (`<= 1.5%`) + deterministic left→right mirroring |
| **Silhouette IoU Gaming** | A solid blob scores `0.95` outer IoU while plugging all internal holes | `stage5_visual_diff.py` scores **Outer Silhouette IoU + Internal Aperture IoU + Edge F1** |
| **Neural Triangle-Soup Boolean Crashes** | Raw AI meshes fail OCCT/FreeCAD Booleans on slivers & coplanar seams | `manifold3d` exact CSG union with intentional root embedment + companion `.FCMacro` B-Rep |
| **Hardcoded Printer Shrinkage Hacks** | Tweaking CAD holes ruins nominal dimensions across printers/filaments | Strict split between immutable `SPEC.yaml` and `printer_profile.yaml` + `print_fit_gauge.stl` |
| **Silent Metrology Bugs** | Broken verification script reports false `PASS` | `tests/test_metrology_fault_injection.py` injects 5 synthetic defects and asserts 100% detection |

---

## Repository Structure

```text
image-to-cad-pipeline/
├── AGENTS.md                              # Universal AI agent SOP, 8 engineering laws & circuit breakers
├── README.md                              # Architecture guide, visual overlays & quickstart
├── SECURITY.md                            # Local-first privacy & zero-leak audit policy
├── requirements.txt                       # Isolated geometry, CSG & metrology dependencies
├── assets/
│   ├── hero_banner.jpg                    # Flagship repository hero banner
│   └── pipeline_overlay.jpg               # 6-stage visual workflow infographic
├── prompts/
│   ├── 01_frontier_llm_spec_extraction.md # Concept -> SPEC.yaml, ASME datums & FMEA prompts
│   ├── 02_image_generation_multiview.md   # Calibrated 4-view clay optics & negative prompts
│   └── 03_visual_audit_and_critique.md    # Hostile VLM visual diff & ensemble selection prompts
├── schemas/
│   ├── spec_schema.json                   # Strict JSON Schema for SPEC.yaml
│   └── printer_profile_schema.json        # Strict JSON Schema for printer_profile.yaml
├── templates/
│   ├── SPEC.example.yaml                  # Generic aerospace/robotics hybrid bracket example
│   └── printer_profile.example.yaml       # Generic CoreXY 0.4 mm FDM compensation profile
├── workflows/
│   ├── wf_pixal3d_mv_1536.json            # Pixal3D Multi-View (TRELLIS.2 O-Voxel 512³ -> 1536³)
│   ├── wf_hi3d_refine.json                # Hi3D v1.0 (SPARC3D 1024³ Mesh Refiner)
│   └── wf_hunyuan3d_2mv.json              # Hunyuan3D-2mv Turbo (4-View DiT 384³)
├── scripts/
│   ├── download_models.py                 # 8-stream resumable HuggingFace model downloader
│   ├── stage1_prepare_views.py            # Alpha cleanup, RGBA premultiply & Gate 1 drift check
│   ├── stage2_run_ensemble.py             # Local ComfyUI 3-engine orchestrator + VRAM flushing
│   ├── stage3_condition_mesh.py           # Debris prune, scale lock, datum align & X=0 mirror
│   ├── stage4_hybrid_cad_fusion.py        # 192-seg analytical CSG + FreeCAD .FCMacro export
│   ├── stage5_verify_metrology.py         # Zero-trust independent STL metrology inspector
│   ├── stage5_visual_diff.py              # Silhouette IoU, Aperture IoU & Edge F1 diff sheet
│   ├── make_fit_gauge.py                  # 12-minute physical clearance calibration coupon
│   └── security_audit.py                  # Automated zero-leak secret & path scanner
└── tests/
    └── test_metrology_fault_injection.py  # Adversarial pytest suite testing the metrology inspector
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
