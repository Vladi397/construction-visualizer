# Building process: finding the wall automatically

**Phase 3, milestone M4 (model integrated).** Built 22–27 November 2026.
Organised by the seven essential questions for documentation.

## 1. What is the problem or question to solve?

The app shows a client their own house before and after a stone is laid on it.
Up to M3 that worked only once someone had marked the wall by hand, by
dragging four corners over the photo. A client will not do that, and I do not
accept it as the product either: it is a stand-in, not a feature.

So the question is: **can the app find the wall in a client's photo by itself,
leave out what must not be covered (windows, doors, roof, plants, sky), and do
it well enough that the preview looks right?** And without generative AI: the
preview has to show the real house and the real stone, never an invented one.

## 2. Why is this a relevant problem or question?

My father's company lays the same stones as its competitors. What can set it
apart is the before/after preview: a client sees their own house in the stone
they are choosing, before anything is ordered. That preview is only useful if
a client can get it on their own, from one photo, in seconds. Marking the wall
by hand takes time and some skill, so as long as that step is there, the
preview stays a demo for the office instead of a tool for clients.

It is also the step the rest of the plan depends on: M5 (rendering quality)
and M7 (testing against real finished jobs) both need a wall that is found
automatically.

## 3. How are you going to solve this?

**A segmentation model that labels every pixel.** The model choice was closed
in Phase 1 ([decision record](../phase1-model-choice/README.md)): SegFormer-B1,
pre-trained on ADE20K, fine-tuned on our classes (facade, plinth, path, step,
floor, interior wall, opening, background). It fits the laptop's 4 GB GPU. It
is a classifier: it decides which pixels are wall, it does not draw anything.

The work went in five steps, each tested before the next:

1. **Train on real facades.** The CMP Facade Database (606 labelled facades,
   CC BY-SA), mapped onto our classes: facade, and windows, doors, balconies and
   the like as openings. 17 minutes on the RTX 3050. → model `cmp-b1`
2. **Score it on real houses** it never saw: the four showcase houses, marked
   by hand in the proof of concept. It had learned openings, but often called
   sky, gardens and streets wall, because CMP photos are cropped tight to the
   facade.
3. **Add a context veto.** The ADE20K model it started from knows sky, plants,
   ground and vehicles well, so a pixel it calls one of those cannot be wall.
4. **Put it in the app.** `poc/serve.py` adds `POST /api/segment`: a photo in,
   the wall out as a mask. The editor got a *Find the wall* button, the
   showcase an *Add your house* tile.
5. **Teach it roofs.** Neither model knows roofs, so stone ran onto them. With
   no roof labels available, I downloaded 1000 openly licensed house photos
   (Flickr via Openverse, commercial-use licences only, credits kept) and let
   three models label them together: `cmp-b1` for facade and openings, the
   veto for sky and plants, and CLIPSeg asked for "roof". Pixels `cmp-b1` was
   unsure about are ignored, and photos that are not a house seen from outside
   are dropped (419 of 1000 kept). Trained on CMP plus these, twice: with the
   first 228 houses (`web-b1`) and with all 419 (`web2-b1`). About 20 minutes
   each; the GPU stayed below 80 °C.

The scripts: `dataset/import_cmp.py`, `dataset/fetch_photos.py`,
`training/train.py`, `training/pseudo_label.py`, `training/predict.py`,
`poc/serve.py`. How to rerun each is in [training/README.md](../../training/README.md).

## 4. What are the results?

Scored on the four hand-marked showcase houses (IoU: overlap with the hand
marking, 1.0 is perfect):

| Model | Facade | Openings | Background | Extra models in the app |
|---|---|---|---|---|
| Pre-trained, before any training | 0.37 | 6% found | – | – |
| `cmp-b1` | 0.29 | 0.52 | 0.62 | none |
| `cmp-b1` + veto (the app on 22 November) | 0.48 | 0.52 | 0.79 | 1 |
| `cmp-b1` + veto + roof mask | 0.58 | 0.52 | 0.85 | 2 |
| **`web-b1`: + 228 web houses (the app until December)** | **0.59** | **0.51** | **0.84** | **none** |
| `web2-b1`: + 419 web houses | 0.61 | 0.53 | 0.85 | none |

The trained model learned what its three teachers know, roofs included, so it
needs no extra models at run time, and the veto no longer changes its answer.

On the 150 test photos, side by side, the difference is mostly roofs: the old
app painted stone over roofs and porches, the new model leaves them out.

![Old app and new model on a test photo](results/photo_089-old-vs-new.jpg)
![Old app and new model on a second test photo](results/photo_149-old-vs-new.jpg)

*Photos: "Large detached house, 913 Homestead Street, Baltimore", Baltimore
Heritage, CC0 1.0; "Old Farmhouse", newagecrap, CC BY 2.0; both via Flickr.
Left: the photo; middle: the old app; right: the new model. Orange is where
stone would go.*

**The app used `web-b1`, not the slightly higher `web2-b1`.** On the demo house
`web2-b1` leaves out a pale, peeling strip of plaster: it finds 36% of that
strip, against 93% for `web-b1`. A gap in the wall is the first mistake a
client would see, and the two are level on the four houses.

| `web-b1` | `web2-b1` |
|---|---|
| ![web-b1 on the demo house](results/demo-house-web-b1.jpg) | ![web2-b1 on the demo house](results/demo-house-web2-b1.jpg) |

*Photo: "Street house facade @ Lund", bjaglin, CC BY 2.0, via Flickr.*

**A larger test, and hand labels.** Four houses is a small test, so 25 of the
150 test photos were marked by hand, and 34 web houses were marked by hand for
training (`labeller/mark.py`), with paths, steps and plinths, which no
auto-label has. On the 25 test houses:

| Model | Facade | Openings | Background | Path |
|---|---|---|---|---|
| `cmp-b1` + veto | 0.44 | – | – | 0.00 |
| `web-b1` (the app until December) | 0.54 | 0.48 | 0.84 | 0.00 |
| `web2-b1` | 0.51 | – | – | 0.00 |
| `hand-b1`: + 34 hand-marked houses | 0.55 | 0.50 | 0.84 | 0.07 |
| **`hand2-ftw8k`: + 57 hand-marked houses, from `web-b1`, rare classes weighted (the app now)** | **0.58** | **0.48** | **0.85** | **0.10** |

`hand-b1`, trained from scratch, was the first model to find any path, but on
the demo house it put stone on parts of the roof. Continuing from `web-b1`
instead keeps what it knew about roofs, and counting path pixels three times
in the loss teaches paths without losing the wall. `hand2-ftw8k` is the best
model on every class that scores, and on the demo house, so the app uses it.
The runs in between are in [training/README.md](../../training/README.md).

## 5. What is the quality of the result?

**Good enough to demo on a clear, front-on house; not yet good enough to hand
to clients without checking.**

What works:
- Windows and doors are cut out cleanly, which zero-shot models could not do (6%).
- Roofs, porches, sky, plants and cars stay uncovered on most houses.
- It runs in under a second per photo on the GPU, with one model.

What does not work yet:
- **Metal roofs** and **fences or garden walls in front of a house** still
  sometimes get stone.
- **Paths and plinths** score nothing: CMP has no paths, and the web labels
  only teach what the teachers knew. A client who wants a new driveway is not
  served yet.
- Photos taken at a steep angle, or houses mostly hidden by trees, give patchy
  walls.
- The auto-labels carry their teachers' mistakes. They were good enough to
  teach roofs; they are not a substitute for labels a person has checked.

## 6. How did you validate the quality?

- **Houses it never trained on.** Every score in the table is measured on the
  four hand-marked showcase houses, which are in no training set. Per class,
  not just the average, because a high average can hide a class that fails.
- **A fixed split.** Training photos are held out for validation by a hash of
  their id, so a photo never moves from the validation side to the training
  side between runs.
- **150 separate test photos.** `fetch_photos.py` keeps the demo folder and the
  training folder disjoint in both directions, so the side-by-side comparison
  is on photos neither model trained on.
- **Looking, not only counting.** Contact sheets of the auto-labels before
  training: the first one showed that a search for houses also returns graffiti
  walls, wall art and living rooms, which is why the outdoor-house filter
  exists. And the demo-house check is what decided between `web-b1` and
  `web2-b1`, where the numbers could not.
- **Automated tests.** `training/test_training.py` (8 tests: the split, the
  veto, the label combination, and a short training run whose loss must fall)
  and `dataset/test_intake.py` (10 tests). All pass.
- **End to end.** The app server answers `POST /api/segment` with a mask for
  the demo house; the showcase was tested in the browser with Playwright.

Limits of this validation, stated plainly: **four hand-marked houses is a small
test set.** The step from 0.48 to 0.59 is a clear signal, not a precise number.
The 25 hand-marked test houses confirm the order (0.44 → 0.54), but even 25
cannot separate models a point or two apart, which is why the demo house
still has the last word. The test set has since grown to 37 photos, and
`training/compare.py` resamples them 2000 times: `hand2-ftw8k` beats `web-b1`
on the wall in every resample, and none of the eight models tried after it is
shown to be better (see [training/README.md](../../training/README.md)).
The validation score printed during the web training (0.71–0.73) is measured
partly against auto-labels, so it says how well the model agrees with its
teachers, not how right it is.

## 7. What are your next steps?

1. ~~Hand-mark 20–30 of the test photos~~ Done: 25 test houses and 34
   training houses, see the table in section 4.
2. **Label 50–100 houses from my father's clients**, with roofs, paths and
   fences, and retrain (M2). 34 hand-marked web houses moved paths from 0 to
   0.07: the method works, it needs more houses, and real client houses are
   the ones that matter.
3. **Photograph the stone sheets** the company actually sells, so the preview
   shows the real catalogue (M5).
4. **Try it with clients** and compare previews with finished jobs (M7).
