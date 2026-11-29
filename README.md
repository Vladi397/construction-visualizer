# AI-Powered Construction and Renovation Visualizer

Computer vision for renovation planning: applying a real product catalogue to a
customer's own photo.

A customer photographs a surface of their property — a facade, a plinth, a garden
path, a driveway, a bathroom floor. The finishable part of the photo is isolated,
the customer picks a material from the company catalogue, and the material is
applied to that exact surface at the correct perspective, the correct physical
scale, and under the lighting already present in the original photo.

Every material shown is a product the company actually sells, rendered from
photographs of real completed work. **No generative model appears anywhere in the
rendering path.** That is a hard rule, not a preference, and it is what separates
this from a generic AI mock-up.

| | |
|---|---|
| Student | Vladi Georgiev |
| Programme | Fontys, Semester 4 |
| Budget | 140 hours |
| Governing document | [`Construction-Visualizer-Project-Plan.docx`](Construction-Visualizer-Project-Plan.docx) (v1.0, 24 September 2026) |

## Status

**At milestone M3: the thin end-to-end slice, reached 1 October 2026.**

One photo, one material, a manually marked surface, and a composited preview —
with no machine learning in it yet. This was the plan's critical milestone: it
proves the rendering path independently of the model, so there is a demonstrable
product regardless of how training goes.

| | Milestone | Status |
|---|---|---|
| M1 | Research complete, stack fixed | Segmentation closed: SAM 2 labels, SegFormer-B1 is fine-tuned ([labeller](research/phase1-segmentation/README.md), [model](research/phase1-model-choice/README.md)). Shading and reference sheets recorded. Plane estimation open. |
| M2 | Dataset labelled (~500 images) | Tooling ready: photo intake and labelling tool. No photos yet |
| **M3** | **Thin end-to-end slice** | **Done** |
| M4 | Model integrated | First version: **Find the wall** in the editor and **Add your house** in the showcase (`poc/serve.py`), SegFormer-B1 trained on 606 CMP facades and 228 auto-labelled web houses, roofs included ([building process](research/phase3-auto-wall/README.md)). Paths and fences still need real labels |
| M5 | Rendering quality complete | Partial — scale anchoring still uses a typed measurement |
| M6 | Application and site deployed | Partial — company site exists, visualizer not ported |
| M7 | Validated and documented | Not started |

The segmentation benchmark is done and it changed the plan. SAM 2 reproduces
hand-marked **ground** surfaces at 0.88–0.92 IoU from a single click, but tops
out at 0.30–0.65 on **walls**, because it returns a visually coherent region —
the whole building, roof included — rather than a semantic surface with the
windows cut out. That is measured evidence for fine-tuning rather than shipping
an off-the-shelf model, and it pushes the Phase 2 labelling estimate from 9
hours to 12–14. Full reasoning in
[the decision record](research/phase1-segmentation/README.md).

The second benchmark chose the model to fine-tune. Zero-shot, SegFormer B0, B1,
B2 and Mask2Former score the same on our houses (wall IoU 0.37–0.38, 6% of
openings found), so fit and speed decided it: a Mask2Former training step needs
4.0 GB, more than the laptop's 4 GB GPU can give, while **SegFormer-B1** needs
1.3 GB. See [the decision record](research/phase1-model-choice/README.md).

The tooling for Phases 2 and 3 is built and tested ahead of the photos:
[photo intake](dataset/README.md), a SAM 2 [labelling tool](labeller/README.md)
that answers a click in about 0.2 s, and the [fine-tuning
pipeline](training/README.md). On a four-photo practice set the pipeline already
leaves the roof out and cuts the windows out of a house it never trained on,
which is what neither SAM 2 nor any pre-trained model could do.

The next tasks on the critical path, in order:

1. Photograph proper material reference sheets: about 3 by 3 m of finished work,
   in even light, with a tape measure in frame, at 10 px/cm or more (see [the
   decision record](research/phase1-reference-sheets/README.md)). Longest lead
   time in the project, weather-dependent, and nothing else can absorb the delay.
2. Collect about 500 photos from the company archive and own capture, plus
   before/after pairs of finished jobs for validation, and run them through
   `dataset/intake.py`.
3. Label them with the labelling tool, one part at a time, openings as class 7.
4. Label 50 to 100 real house photos with their roofs, so the model learns
   where a wall ends: the openly licensed photos in `dataset/demo/` are a start.
   Then retrain; on the GPU a run takes about 17 minutes.
5. Close the last open part of M1: monocular surface normals versus vanishing
   lines. Least urgent, because the proof of concept already works manually.

## Run the proof of concept

No install, no server, no build step:

```
poc/showcase.html   the customer view  — pick a house, pick a stone, drag the before/after slider
poc/index.html      the surface editor — mark surfaces on a new photo
```

Open either one in Chrome or Edge. `assets.js` must stay next to them.

To rebuild the generated bundles after changing a tool or adding a photo:

```sh
py -3 -m pip install -r requirements.txt

cd poc
py -3 tools/build_assets.py source      # -> assets.js, assets/materials/*.jpg
py -3 tools/build_showcase.py           # -> showcase.js
py -3 tools/build_showcase.py --preview <folder>   # check masks on a new house
py -3 tools/build_web.py                # -> web/ (publishable copy)
```

## How the pipeline works

The realism does not come from segmentation — modern models already isolate a wall
reliably. It comes from the three steps after it, which is where the engineering
effort is deliberately concentrated.

1. **Surface.** Four corners are dragged onto a rectangle lying flat on the
   surface, with add and remove brushes to fix the area. This is the plan's manual
   fallback; at M4 the segmentation model replaces it.
2. **Plane.** A homography maps the corners to a flat rectangle. One real
   measurement is entered and the other side, plus the area in m², is recovered
   from perspective, assuming a standard phone camera (focal length about 0.6 of
   the image diagonal).
3. **Material.** Each material is a sheet cut from a photo of real finished work
   with the perspective removed, made seamless with a minimum-error seam cut
   (Efros and Freeman, 2001). A seed only translates the sheet — it never rotates
   or rescales it, so mortar lines stay level and a 30 cm stone stays 30 cm. The
   seed is persisted with every preview, so the image attached to a quote is
   guaranteed to be the image the client was shown.
4. **Light.** A wide median filter over the original surface's brightness gives a
   light map. The filter wipes out the old stones and joints but keeps sharp
   shadow edges. It is multiplied over the new material in linear light.

## Repository layout

| Path | Contents |
|---|---|
| `Construction-Visualizer-Project-Plan.docx` | The governing plan: scope, 140-hour breakdown, milestones, risks |
| `Construction-Visualizer-Project-Proposal*.docx` | Proposal stage, superseded by the plan |
| `poc/` | The M3 proof of concept — plain JavaScript, no build step |
| `poc/index.html` | Surface editor |
| `poc/showcase.html` | Customer view, four pre-marked houses |
| `poc/tools/` | Asset tooling: sheet cutting, light flattening, seam cuts, geometry |
| `poc/source/` | Original photographs |
| `poc/assets/materials/` | Seamless sheets, plus `*_raw.jpg` as cut from the photos |
| `poc/demo-images/` | Before/after and pipeline images for slides |
| `research/phase1-segmentation/` | The M1 segmentation benchmark: script, decision record, result images |
| `research/phase1-model-choice/` | SegFormer vs Mask2Former: script, decision record, result images |
| `research/phase1-shading/`, `research/phase1-reference-sheets/` | Decision records for the light map and for capturing material sheets |
| `research/phase3-auto-wall/` | Building process for M4, finding the wall automatically, by the seven essential questions |
| `dataset/` | Photo intake and the class set; photos and labels themselves are git-ignored |
| `labeller/` | The SAM 2 assisted labelling tool, run locally |
| `training/` | Fine-tuning, evaluation and prediction for the segmentation model |
| `presentation/` | Sprint demo deck and its images |
| `Stone Visualizer Demo.pdf` / `.pptx` | The delivered 1 October presentation |

## Known limitations

Carried over from the POC, and all of them already have a response in the plan:

- **Recovering the second dimension is sensitive to corner placement.** Moving one
  corner a few pixels noticeably changes the computed width. This is why the plan
  specifies an in-frame reference (a door leaf, a brick course, an A4 sheet) rather
  than a typed measurement.
- **Material sheets run out on large surfaces.** A cut sheet repeated as-is shows
  straight seams. The seam cut fixes most of it, but real sheets need to be
  photographed larger and in even light. The green flagstone sheet has a shadow
  line baked into it.
- **The light map carries over dirt.** On the floor scene, dark wet patches of
  screed show up on the new tiles. Lowering the strength helps; intrinsic image
  decomposition is the proper fix.
- **Material sizes are estimates** taken from the photos (33 cm tiles, about 42 cm
  of stacked panel rows, flagstone around 25 to 35 cm) and need checking against
  the real products.

## Out of scope

Recorded so that scope is not reopened mid-project: 3D reconstruction from
customer video and navigable 3D previews, AR preview through the phone camera,
native mobile applications, and automated quantity take-off, pricing or ordering
integration.

The reference sheets, the catalogue model and the seeded sampling system all
transfer directly into a future 3D implementation — the sheets become the scene
textures and the catalogue is unchanged. The excluded work is deferred, not wasted.
