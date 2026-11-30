# 01 — Frontier LLM Prompting: Concept to `SPEC.yaml`

Use a frontier reasoning LLM (Claude, Gemini, GPT-5/o-series, or equivalent) **before** generating 3D geometry. Its job is to decompose any rough idea, napkin sketch, or product brief into a strict, machine-verifiable engineering specification (`SPEC.yaml`) that separates **organic/sculptural form** from **precision functional B-Rep interfaces**.

---

## Prompt 1A — Master Specification & Datum Extraction

Copy and replace the bracketed `[FIELDS]` with your target part:

```markdown
You are a Principal Mechanical Design & Additive Manufacturing Engineer operating under ASME Y14.5 and zero-trust metrology rules.

### Target Part Brief
- **Part Name:** [e.g., Modular UAV Gimbal Housing / Ergonomic Handheld Enclosure / Aerospace Sensor Bracket]
- **Primary Function & Load Case:** [e.g., Supports 1.2 kg camera payload on a 120 mm cantilever arm; subjected to 3G vibration]
- **Target Envelope (mm):** [e.g., max 180 x 140 x 120 mm to fit a 256 mm FDM build plate]
- **Mating Hardware / Interfaces:** [e.g., 4x M4 countersunk mounting flange on rear face, 2x Ø8.00 mm H7 dowel bosses, 1x 28 mm cable passthrough]
- **Aesthetic / Organic Requirements:** [e.g., Generative lattice outer shell with sharp triangular lightening cutouts, recessed internal ribbing, bilateral X=0 symmetry]
- **Target Material & Process:** [e.g., FDM 0.4 mm nozzle in PETG-CF / ASA / PLA+]

### Mandatory Engineering Separation Rule
1. **AI-3D Domain (Organic Form Only):** Sculptural surfaces, lattices, fillets, ergonomic contours, and organic ribbing.
2. **Parametric B-Rep / CSG Domain (Functional Interfaces Only):** Mounting plates, bolt patterns, countersinks, dowel pins, bearing seats, threads, snap-fits, and Datum A/B/C reference planes. NEVER let neural 3D models approximate precision mating geometry.

### Deliverable
Produce:
1. A complete, valid `SPEC.yaml` following `schemas/spec_schema.json` including:
   - ASME Y14.5 3-2-1 Datum Reference Frame (`datum_A_primary_plane`, `datum_B_symmetry`, `datum_C_orientation`)
   - Material qualification & long-term creep-derated safety factor (`SF >= 3.0`)
   - Minimum printable strut wall thickness (`>= 6 * extrusion_width`)
   - Exact nominal dimensions + bilateral tolerances for every functional hardware feature
   - Transition-zone organic blend radii (`k >= 3.0 mm`) to avoid stress-riser "hockey-puck" junctions
   - Semantic visual assertions (window counts, symmetry flags, apex sharpness limits)
2. A concise **Failure Mode & Effects Analysis (FMEA)** listing the top 5 manufacturing, print-orientation, or assembly traps specific to this geometry and how `SPEC.yaml` prevents each one.
3. Exact prompts for **Stage 1 Multi-View Clay Image Generation** (Front, Left, Back, Right, and 3/4 Hero) locked to the datums above.
```

---

## Prompt 1B — Mechanical-Only vs. Hybrid Decision Matrix

Ask the frontier LLM to classify your part before choosing a pipeline branch:

```markdown
Evaluate the attached brief/sketch and classify every sub-feature into:
- **PURE_BREP:** Prismatic brackets, enclosures, gears, shafts, PCBs, threaded bosses -> bypass Stage 2 AI-3D entirely and generate deterministic CAD directly via `manifold3d` / CadQuery / FreeCAD.
- **HYBRID_SCULPTURE_BREP:** Organic/generative shells, ergonomic grips, lattice structures with precision bolt/dowel interfaces -> run Stages 1–5 (Multi-View Clay -> Local 3-Engine AI-3D -> Mesh Conditioning -> Analytical CSG/B-Rep Fusion -> Zero-Trust Metrology).

Output a JSON feature table mapping each feature to its domain, datum, tolerance, and verification method.
```

---

## Prompt 1C — Tolerance & Print-Physics Review Prompt

Before slicing or exporting, feed your draft `SPEC.yaml` and `printer_profile.yaml` back into a frontier LLM for an adversarial review:

```markdown
Audit the attached `SPEC.yaml` and `printer_profile.yaml` as a hostile QA inspector. Specifically check for:
1. **Decoupling violation:** Are printer shrinkage/clearance hacks accidentally hardcoded into `SPEC.yaml` instead of `printer_profile.yaml`?
2. **Z-layer shear trap:** Are any load-bearing pegs or thin tabs (`<= 10 mm`) oriented straight along the print Z-axis?
3. **Trapped support trap:** Do recessed internal cavities create `> 50°` overhangs unreachable from the build plate?
4. **Creep failure:** Is standard PLA specified for continuous static cantilever loads or warm environments (`> 45°C`)?
5. **Perimeter quantization:** Are any ribs thinner than `6 * extrusion_width`?

Return a prioritized list of blockers (`FAIL`) and warnings (`WARN`) with exact YAML diffs to fix every blocker.
```
