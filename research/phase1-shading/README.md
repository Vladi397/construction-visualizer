# Decision record: shading transfer

**Phase 1, one of the decisions the plan closes at the end of the research
phase.** Recorded 15 November 2026. Made in practice during M3; written down
here so it is a decision rather than a habit.

## The question

The plan lists two ways to carry the original photo's lighting onto the new
material: a **low-pass luminance** map, or **intrinsic image decomposition**,
the higher-effort alternative "if time allows".

## What the proof of concept does

`poc/index.html`, `computeShading()`:

1. Luminance of the surface, in linear light, at 1/8 of the photo's resolution.
2. A wide median filter over it, 128 px across by default (`detail` = 8 cells of
   8 px, either side). The window is wider than any stone or joint, so the old
   texture disappears, but a median keeps a sharp step such as a shadow edge,
   where a blur would smear it.
3. A 3 × 3 smoothing pass, then normalised so the surface's average is 1, so
   the map only moves brightness up and down around the material's own.
4. Multiplied over the new material in linear light, at a strength of 0.9 by
   default.

## Evidence

- **It does the job the plan gave it.** On the garden path the hedge shadow
  lands on the new stone exactly where it was, with a crisp edge
  (`poc/demo-images/6_light-map.jpg`). It is the step that does the most for
  realism in the pipeline, and the demo audience saw it.
- **It works across all eight scenes** in the proof of concept: four demo
  photos and four showcase houses, walls, paths and an indoor floor.
- **It has one known failure.** A median cannot tell a shadow from a dark
  stain. On the unfinished floor, wet patches of screed come through onto the
  new tiles. The scene runs at strength 0.4 to hide it.

## Decision

**Low-pass luminance, as built.** Intrinsic decomposition is not started.

The reason is cost against evidence. The low-pass map already delivers the
realism gain the plan expected from this step, and its one failure has a
working mitigation. Intrinsic decomposition would buy a fix for stains and dirt
at a cost the 30-hour rendering phase does not have room for while the model is
still unbuilt.

## When to revisit

Reopen this if the **practitioner review in Phase 7** judges carried-over dirt
unacceptable on real customer photos. That is the test that matters: whether a
preview would survive being shown to a paying client, not whether it looks
right to me.

Until then the strength slider stays exposed in the editor, so a bad case can
be corrected by hand.
