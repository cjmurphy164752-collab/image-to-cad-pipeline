# 03 — Frontier VLM Zero-Trust Visual Critique Prompting

Metrics alone can be gamed (for example, a solid blob can score `0.95` outer Silhouette IoU while completely filling in internal cutouts). Always pair quantitative metrology (`stage5_verify_metrology.py`) with a **Vision-Language Model (VLM) hostile visual audit** on your 6-view CAD turntable and visual diff overlay.

---

## Prompt 3A — Hostile Side-by-Side Visual Diff Audit

Attach `VISUAL_DIFF_SHEET.png` (showing Reference Clay View | Rendered CAD Ortho | Alpha Overlay | Pixel Diff Heatmap) and run:

```markdown
You are a Zero-Trust Dimensional QA Inspector reviewing a 2D-to-CAD reconstruction.
Compare the **Reference Clay View** against the **Rendered CAD Model** and **Diff Heatmap**.

Do NOT praise the render. Look exclusively for geometric defects across these 6 categories:
1. **Silhouette Fidelity:** Any pinched tips, bloated regions, or missing chamfers (`> 2%` drift).
2. **Aperture / Cutout Fidelity:** Are sharp triangular/polygonal windows preserved as crisp vertices, or dulled/split/filled with thin membranes? Count each window explicitly.
3. **Internal Depth vs. Hollowness:** If the design requires layered internal ribbing, is internal structure present without un-drainable pockets?
4. **Symmetry & Seam Artifacts:** Any V-crease pinch or stepped seam along the midline plane (`X = 0`).
5. **Hardware Transition Zones:** Do mounting flanges, pegs, or bosses blend cleanly into organic walls (G2 transition), or do they look like harsh stamped cylinders with sharp stress-riser corners?
6. **Printability Eyeball Check:** Any paper-thin floating spikes, overhangs unreachable by tree supports, or unprintable needles (`< 2.0 mm`).

Output a structured table: `| Defect ID | Zone | Severity (BLOCKER/MINOR) | Exact Root-Cause Stage (1..4) | Concrete Fix |`
If ZERO blockers remain, stamp `VISUAL_GATE: PASS`. Otherwise stamp `VISUAL_GATE: FAIL`.
```

---

## Prompt 3B — 3-Engine Ensemble Winner Selection

Attach the side-by-side comparison grid (`ensemble_comparison.png`) showing **Pixal3D-MV (`1536³`)**, **Hi3D v1.0 (`1024³`)**, and **Hunyuan3D-2mv Turbo (`384³`)** renders alongside their IoU scores:

```markdown
Inspect the three candidate meshes produced by our local 3-engine AI-3D ensemble alongside the reference clay views and quantitative scores (Silhouette IoU, Aperture IoU, Edge F1).

Select:
1. **Best Base Topology Winner:** Which engine preserves global proportions, hole counts, and symmetry with the fewest topological hallucinations?
2. **Refinement Decision:** Should we feed the winner into Hi3D SPARC3D (`1024³`) for high-frequency detail sharpening, or promote it directly to Stage 3 mesh conditioning?
3. **Required Conditioning Ops:** Specify exact parameters for `stage3_condition_mesh.py` (mirror plane, membrane prune threshold, scale target, datum offset).
```
