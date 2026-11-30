# 02 — Multi-View Clay Image Generation Instructions

Garbage optics in = warped CAD out. Local neural 3D reconstruction models (Pixal3D-MV, Hi3D SPARC3D, Hunyuan3D-2mv) degrade sharply when fed glossy dark renders, dramatic shadows, cluttered backdrops, or inconsistent perspective angles.

Follow this **Calibrated Clay Multi-View Protocol** to generate rock-solid inputs for Stage 2.

---

## Non-Negotiable Optical Rules

1. **Matte Neutral Clay Material (`#B8B8B8`):** Strip glossy paint, metallic reflections, carbon weave, and black-on-black materials. Specular highlights fool AI-3D models into hallucinating raised bumps; dark shadows fool them into carving bogus holes.
2. **Pure White Studio Backdrop (`#FFFFFF`):** Zero floor shadows, zero gradients, zero props, zero text, zero pedestals/stands unless part of the CAD geometry.
3. **True Orthographic Framing (`>= 200 mm` telephoto equivalent):** Perspective wide-angle lenses bloat front features by `+15%` and shrink rear features by `-15%`. Always prompt for **orthographic architectural elevation views**.
4. **4 Canonical Views + 1 Hero View:**
   - `view_front.png` (`0°` azimuth, `0°` elevation)
   - `view_left.png` (`-90°` azimuth, `0°` elevation)
   - `view_back.png` (`180°` azimuth, `0°` elevation)
   - `view_right.png` (`+90°` azimuth, `0°` elevation — or exact horizontal flip of `view_left.png` for bilaterally symmetric parts!)
   - `hero_white.png` (`35°` front 3/4 view on pure white `#FFFFFF` for Hi3D `1024³` high-frequency surface refinement)
5. **Strict Margin & Scale Lock:** The object should fill `78–84%` of a square `1024×1024` frame, centered vertically and horizontally across all 4 views so epipolar height drift stays `<= 1.5%`.
6. **Hardware Exclusion Rule:** Do **not** try to make the image generator draw tiny bolt threads, countersinks, or exact dowel tolerances—keep mating zones as clean smooth bosses or flat stubs, and fuse exact B-Rep hardware in Stage 4!

---

## Prompt Template 2A — Initial Concept Exploration (3/4 Hero)

```text
Industrial design studio render of [PART DESCRIPTION — e.g., a futuristic lightweight aerospace sensor housing with tapered sculptural ribs and sharp triangular lightening cutouts].
Material: uniform matte light-gray industrial clay (#B8B8B8), zero specular highlights, subtle soft ambient occlusion in crevices.
Lighting: even shadowless softbox studio lighting from all sides.
Background: pure solid white (#FFFFFF), completely isolated floating object, no floor, no drop shadow, no pedestal, no text, no dimensions.
Camera: clean 3/4 front hero view, telephoto 200mm lens (minimal perspective distortion), centered with 10% white margin on all four edges.
Crisp geometric edges, razor-sharp cutout vertices, high structural clarity.
```

---

## Prompt Template 2B — Locked 4-View Orthographic Clay Turnaround

When your image generator supports reference-image conditioning (recommended), feed your approved `hero_white.png` as reference and generate each canonical view sequentially:

### Front Orthographic (`view_front.png`)
```text
Strict orthographic FRONT elevation view (0 degrees yaw, 0 degrees pitch, true parallel projection, zero perspective distortion) of the exact same object from the reference image.
Exact same silhouette, cutout geometry, rib thickness, and proportions.
Uniform matte neutral-gray clay (#B8B8B8), soft diffuse shadowless ambient occlusion lighting, floating on pure solid white (#FFFFFF) background.
Centered in a 1:1 square frame filling 80% of frame height with equal white margins.
No floor, no shadow, no stand, no watermark, no background elements, no symmetry errors.
```

### Left Orthographic (`view_left.png`)
```text
Strict orthographic LEFT side profile elevation view (-90 degrees yaw, 0 degrees pitch, true parallel projection, zero perspective distortion) of the exact same object from the front reference view.
Top-most and bottom-most landmark vertical heights MUST match the front view exactly (epipolar alignment locked).
Uniform matte neutral-gray clay (#B8B8B8), soft diffuse shadowless lighting, pure solid white (#FFFFFF) background, centered at identical 80% vertical scale.
No floor, no cast shadow, no text, no extra attachments.
```

### Back Orthographic (`view_back.png`)
```text
Strict orthographic REAR elevation view (180 degrees yaw, 0 degrees pitch, true parallel projection, zero perspective distortion) of the exact same object from the front and left reference views.
Exact matching height, width, and silhouette envelope as the front view, showing the clean rear mounting interface area and internal structural depth.
Uniform matte neutral-gray clay (#B8B8B8), soft diffuse shadowless lighting, pure solid white (#FFFFFF) background, centered at identical 80% vertical scale.
```

### Right Orthographic (`view_right.png`)
- **For bilaterally symmetric parts (`X = 0` mirror):** Generate `view_right.png` deterministically by horizontally flipping `view_left.png` (`stage1_prepare_views.py --mirror-left-to-right`). This guarantees `0.00%` left/right hallucination!
- **For asymmetric parts:** Prompt with `+90 degrees yaw, 0 degrees pitch` using the exact same template as Left Orthographic.

---

## Negative Prompt Checklist (Always Exclude)

```text
glossy, metallic, chrome, reflective, dark background, dramatic rim lighting, harsh shadows, drop shadow, studio floor, wood table, mounting plaque, bolts, screws, text labels, watermark, dimension lines, wide angle perspective, fisheye, cropped edges, blurry contours, melted blobs, extra floating debris
```

---

## Gate 1: Prepare & Validate Views Before Running Local 3D AI

Run Stage 1 to strip background halos, emit exact `1024×1024` premultiplied black-background RGBA inputs for Pixal3D-MV, white-background hero inputs for Hi3D, and assert `<= 1.5%` cross-view height drift:

```bash
python scripts/stage1_prepare_views.py \
  --front  ./my_project/views_raw/front.png \
  --left   ./my_project/views_raw/left.png \
  --back   ./my_project/views_raw/back.png \
  --right  ./my_project/views_raw/right.png \
  --hero   ./my_project/views_raw/hero.png \
  --out-dir ./my_project/views_prepared \
  --max-drift-pct 1.5
```
