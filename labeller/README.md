# Labelling tool

The Phase 2 labelling tool. SAM 2 draws the outline from a click or a box; you
choose the class and accept it. It is built around what the Phase 1 benchmark
found (`research/phase1-segmentation/`): one click is enough for ground,
walls need a few clicks per part, and openings have to be taken out by hand.

## Run it

```sh
.venv\Scripts\python labeller/server.py
```

Then open http://localhost:8010. The model loads in the background, about 10 s
the first time. It labels whatever `dataset/intake.py` put in `dataset/images/`.

| Flag | Default | |
|---|---|---|
| `--data` | `dataset` | folder with `images/`, `labels/` and `classes.json` |
| `--port` | `8010` | |
| `--model` | `facebook/sam2.1-hiera-tiny` | any SAM 2 checkpoint on Hugging Face |
| `--device` | `auto` | `cuda` when PyTorch has a GPU, otherwise `cpu` |

It only listens on 127.0.0.1, so it is not reachable from the network.

## How to label a photo

1. **Pick the class** with `1`–`7`.
2. **Click the surface.** SAM 2 outlines it. A single click offers three
   options; `Tab` steps through them. Right-click (or shift-click) anything
   that should be left out, and the outline updates.
3. **Press `Enter`** to accept the part.
4. **One part at a time.** A facade made of a gable, a porch and a side wall is
   three parts, not one prompt. Three clicks per wall part works best; for a
   roughly rectangular part, drag a box with the Box tool (`W`) instead.
5. **Take out the openings.** Windows, doors, fixtures and planting are class 7.
   Click them like any surface, or paint them with the brush (`E`). An opening
   always wins: accepting a wall over an opening already marked leaves the
   opening alone, so the order does not matter.
6. **Press `D`** when the photo is finished. Only photos marked done go into
   training.

`R` erases back to background. `U` paints pixels as *unsure*: training ignores
them, which is the right answer for a blurred edge or something you cannot
decide. `Ctrl Z` undoes, `F` fits the photo to the screen, the mouse wheel
zooms, and holding `Space` while dragging moves the photo. `N` and `P` go to
the next and previous photo, saving on the way.

## What it writes

For each photo, in `dataset/labels/`:

- `<id>.png`: a single-channel label map the size of the photo, holding the
  class ids from `dataset/classes.json`, with 255 for unsure.
- `<id>.json`: whether it is done, the seconds spent on it, and every part with
  the clicks or box that produced it.

Both are written to a temporary file first and then swapped in, so a crash in
the middle of a save never leaves half a label.

## The clock

The header shows the time spent, and once one photo is done, how long
**500 photos** would take at that pace. That number checks the decision
record's estimate: Phase 2 labelling was re-estimated at 12–14 hours after the
benchmark. The clock only runs while the page is visible and something was
touched in the last minute, so a tab left open over lunch does not count.

## Notes

- **The first click on a photo waits while it is read**, about 3 s on this
  laptop's CPU. After that every click takes about 0.2 s, because the photo is
  read once and kept for the last four photos.
- **`sam2.1-hiera-tiny` is a video checkpoint loaded into the image model.**
  Transformers warns about it, as it did in the benchmark. The output is
  valid; a proper image checkpoint can be passed with `--model` when one is
  published.
