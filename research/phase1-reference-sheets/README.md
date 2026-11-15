# Decision record: reference sheet capture

**One of the decisions the plan closes before Phase 2 starts: "reference sheet
capture resolution and physical coverage".** Recorded 15 November 2026.

## The question

Every material shown is a sheet cut from a photograph of real finished work. How
much wall should one photograph cover, and at what resolution, so that a sheet
neither repeats visibly nor goes soft?

## What the proof of concept taught

The six current sheets were cut from whatever job photos existed. They cover
between 0.66 m and 1.6 m across (`poc/tools/build_assets.py`), and two problems
followed from that:

- **They run out.** Repeated across a whole facade, a 1.4 m sheet shows a grid
  of seams. The seam cut fixes most of it but not all.
- **Uneven light gets baked in.** The green flagstone sheet carries a shadow
  line that cannot be removed afterwards, and the shading step then multiplies
  the house's own shadows on top of it.

## Decision

### Coverage: about 3 × 3 m of finished work per material

About twice the largest current sheet in each direction. That is enough for a
typical facade to be covered by a handful of repeats, which the seam cut can
hide.

### Light: even, with no direct sun

Overcast, or the whole area in shade. The shading step supplies the light at
render time, so the sheet must carry none of its own. This is the fix for the
flagstone problem.

### Scale: a tape measure in frame

The physical size of a stone comes from the sheet. It is the reason a 30 cm
stone stays 30 cm, so it has to be measured, not estimated. The current sizes
are estimates taken from the photos, and checking them against the real
products is still open.

### Resolution: at least 10 px per cm in the finished sheet

This number is derived, so here is the derivation to check it against.

A sheet only has to be as sharp as the photo it lands in, and the editor scales
every photo down to 1600 px on its long side (`MAX_SIDE` in `poc/index.html`).
So the question is how many pixels per centimetre the densest surface reaches
in a photo of that size. Measured from the corner quads of the four demo scenes:

| Scene | Nearest edge | Density |
|---|---|---|
| Unfinished floor | 0.66 m over about 600 px | **about 9 px/cm** |
| Plinth | 0.45 m over about 307 px | about 7 px/cm |
| Entrance wall | 1.45 m over about 648 px | about 4.5 px/cm |
| Garden path | 2.2 m over about 860 px | about 4 px/cm |

The floor close-up sets the bar at about 9 px/cm, so 10 px/cm is the minimum
with a little headroom. A 3 m sheet at 10 px/cm is **3000 px on its long
side**. Two consequences:

- `SHEET_LONG_SIDE` in `poc/tools/build_assets.py` is currently 1200 px. Left
  unchanged, a 3 m sheet would come out at 4 px/cm, well below what the floor
  scene already needs. **It has to go up to 3000 when the new sheets are cut.**
- A modern phone photo is about 4000 px wide. Across 3 m that is about
  13 px/cm before perspective is removed, so one photograph from a few metres
  back is enough, as long as it is taken roughly square to the wall.

## Limitations

- **The 10 px/cm figure rests on four scenes**, and on one close-up in
  particular. If customer photos are taken closer than the floor scene, raise
  it.
- **The bundle grows.** The proof of concept embeds sheets in `assets.js`. Six
  sheets at 3000 px is several megabytes more, which is fine for a demo, but
  the Phase 5 application should load sheets on demand instead.
