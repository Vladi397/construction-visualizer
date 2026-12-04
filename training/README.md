# Fine-tuning pipeline

Phase 3: fine-tune SegFormer on the labelled photos, report per-class IoU, and
produce a checkpoint that M4 can put in place of the hand-drawn mask. The model
and its defaults come from the decision record in
`research/phase1-model-choice/`: SegFormer-B1, 512 px crops, a batch of 2.

```
training/
  data.py           which photos, which split, what a training sample looks like
  train.py          the training loop, evaluation and checkpoints
  predict.py        a checkpoint applied to one photo
  make_fixture.py   a four-photo practice set from the showcase houses
  test_training.py  an end-to-end check, about 40 s on the CPU
```

## Train

```sh
.venv\Scripts\python training/train.py --name first-run
```

It trains on every photo the labelling tool marked **done** in `dataset/`, and
writes to `runs/first-run/` (git-ignored):

| File | |
|---|---|
| `log.csv` | loss and learning rate at every step |
| `metrics.json` | per-class IoU at every evaluation, every 500 steps by default |
| `config.json` | the settings, and exactly which photos were trained on and held out |
| `best/` | the checkpoint with the best mean IoU, with `classes.json` beside it |
| `last/` | the checkpoint at the end |

To try the one upgrade the decision record allows:

```sh
.venv\Scripts\python training/train.py --name b2 --model nvidia/segformer-b2-finetuned-ade-512-512
```

## How it splits the photos

A photo is held out for validation by a hash of its id, not by shuffling, at
15% by default. So a photo never changes sides as more are labelled: a score
from last week and one from today are measured on the same held-out photos,
plus any new ones, never on a photo the model has since trained on.

## What it reports

Per-class IoU, not just the average, because the plan expects facade and
interior floor to perform very differently. A class with no pixels in the
held-out photos gets no score rather than a misleading zero. Pixels labelled
*unsure* (255) are ignored by both the loss and the score.

## Check a result by eye

```sh
.venv\Scripts\python training/predict.py photo.jpg --run runs/first-run/best --overlay check.jpg
```

## Before real labels exist

```sh
py -3 training/make_fixture.py                                      # -> runs/fixture/
.venv\Scripts\python training/train.py --data runs/fixture --name fixture --iters 200 --crop 384 --long-side 768
```

The four showcase houses become a practice set: each hand-marked surface is its
class, and everything the proof of concept kept out of a surface (windows,
doors, pipes, plants) becomes an opening. Trained on three of them for 200
steps on the CPU, SegFormer-B1 reached 0.73 IoU on facade and 0.63 on openings
on the held-out cottage, where the pre-trained model on its own scored about
0.38 on walls and found 6% of openings. With three training photos that only
shows the pipeline learns the right thing, roof left out and windows cut out;
it says nothing yet about the quality of a real run.

## The first real run: CMP Facade on the GPU

```sh
.venv\Scripts\python training/train.py --name cmp-b1 --iters 6000 --eval-every 1000 --workers 4 --test runs/fixture
```

606 CMP facades (`dataset/import_cmp.py`), 520 to train on and 86 held out,
SegFormer-B1 on the RTX 3050 in mixed precision: 17 minutes, 1.1 GB of GPU
memory, 0.16 s a step.

| Scored on | Facade | Openings | Background |
|---|---|---|---|
| 86 held-out CMP facades | 0.58 | 0.72 | 0.65 |
| The four showcase houses (`--test runs/fixture`) | 0.29 | 0.52 | 0.62 |
| The same four, with the context veto | **0.48** | 0.52 | **0.79** |

It learned the task: openings went from 6% found by the pre-trained model to
0.52 IoU on real houses. But CMP photos are cropped tight to a straightened
facade, so the model has seen little sky, garden or street and sometimes calls
them wall. `predict.veto` fixes most of that without retraining: the ADE20K
model it started from is sure about sky, plants, ground and vehicles, and those
pixels cannot be wall.

What neither model knows is **roofs**. ADE20K counts a roof as part of the
building and CMP crops above them, so on a house photographed with its roof the
stone can run onto it. The fix is real labels: houses with their roofs, marked
in the labelling tool. Paths score 0 for the same reason, since CMP has none.

## The second run: 1000 web photos, labelled automatically

```sh
py -3 dataset/fetch_photos.py 1000 dataset/web/images web
.venv\Scripts\python training/pseudo_label.py dataset/web
.venv\Scripts\python training/train.py --data dataset dataset/web --name web2-b1 --iters 8000 --eval-every 1000 --workers 4 --test runs/fixture
```

1000 openly licensed house photos from Flickr (via Openverse; CC BY, BY-SA, CC0
and public domain only, credits in `dataset/web/images/credits.json`). Nobody
marked them; `pseudo_label.py` lets three models do it together: `cmp-b1` for
facade and openings, its context veto for sky, plants and ground, and CLIPSeg
asked for "roof", so roofs are not wall. Pixels `cmp-b1` is unsure about are
ignored, and a photo is kept only when it shows a house from outside: 419 of
the 1000. Trained together with the 606 CMP facades: 20 minutes on the GPU.

Scored on the four hand-marked showcase houses, never trained on:

| | Facade | Openings | Background | Extra models at run time |
|---|---|---|---|---|
| `cmp-b1` | 0.29 | 0.52 | 0.62 | none |
| `cmp-b1` + context veto (the app until now) | 0.48 | 0.52 | 0.79 | 1 |
| `cmp-b1` + context veto + roof mask | 0.58 | 0.52 | 0.85 | 2 |
| `web-b1`: 228 web houses | 0.59 | 0.51 | 0.84 | none |
| **`web2-b1`: 419 web houses** | **0.61** | **0.53** | **0.85** | none |

The new model learned what its three teachers know, roofs included, so the veto
no longer changes its answer. Side by side on the 150 test photos in
`dataset/demo` (never trained on), roofs, porches and garden walls stay
unpainted where `cmp-b1` covered them; metal roofs and fences in front of a
house still sometimes get stone. Four hand-marked houses are a small test: the
step from 0.48 to 0.61 is a clear signal, not a precise number, and
hand-marking 20-30 of the test photos would make it one.

`poc/serve.py` uses `web-b1`, not `web2-b1`. The two are level on the four
houses, but `web2-b1` leaves out a pale, peeling strip of plaster on the demo
house (`demo-house.jpg`: 36% of that strip found against 93%), and a gap in
the wall is the mistake a client sees first.

## The third run: 34 houses marked by hand

```sh
.venv\Scripts\python labeller/mark.py grid  dataset/hand web_008 web_026     # photos with a 0-1000 grid
.venv\Scripts\python labeller/mark.py apply dataset/hand marks.json          # written marks -> labels + overlays
.venv\Scripts\python training/train.py --data dataset dataset/web dataset/hand dataset/hand dataset/hand --name hand-b1 --iters 8000 --eval-every 1000 --workers 4 --test dataset/hand-test
.venv\Scripts\python training/score.py dataset/hand-test runs/web-b1/best runs/hand-b1/best
```

The auto-labels can only teach what their teachers know, so paths, steps and
plinths stayed at 0. 34 web houses were marked by hand with `mark.py`
(facade, openings, roof as background, paths, steps, plinths, and *unsure*
where a tree or fence hides the wall), each checked on its overlay before it
counted. Eight more were dropped: night shots, infrared and black-and-white
prints, and one building already in the set. Their auto-labels were removed
from `dataset/web`, so no photo has two answers. The hand set is repeated
three times in training so 34 clean labels weigh against 385 auto ones.
20 minutes on the GPU, below 80 °C.

Scored on 25 test houses marked by hand (`dataset/hand-test`, never trained
on), which replace the four showcase houses as the test:

| | Facade | Openings | Background | Path | Step | Plinth |
|---|---|---|---|---|---|---|
| **`web-b1` (in the app then)** | 0.54 | 0.48 | 0.84 | 0.00 | 0.00 | 0.00 |
| `hand-b1` | 0.55 | 0.50 | 0.84 | 0.07 | 0.01 | 0.00 |

The context veto changes neither model's score. `hand-b1` is the first model
to find any path, but the gain on walls is within what 25 photos can measure,
and on the demo house it puts stone on patches of the corrugated roof and
leaves out the pale strip at the foot of the wall, the two mistakes a client
sees first. So the app kept `web-b1`. 34 houses are enough to start teaching
paths, not enough to change the wall.

## The fourth run: start from the app's model, weigh the rare classes

```sh
.venv\Scripts\python training/train.py --data dataset dataset/web dataset/hand dataset/hand dataset/hand --model runs/web-b1/best --lr 3e-5 --iters 8000 --eval-every 1000 --workers 4 --test dataset/hand-test --name hand2-ftw8k --class-weight path=3 step=3 plinth=3
```

Three changes, each from common practice for a small set with rare classes:
23 more houses marked by hand (57 in all; 9 more rejected as night shots,
filters, renders and black-and-white), training **continues from `web-b1`**
instead of starting again from ADE20K, so what it knows about roofs is kept,
and `--class-weight` counts a path, step or plinth pixel three times in the
loss, so 4% of the pixels are not drowned out by the rest.

On the 25 hand-marked test houses:

| | Facade | Openings | Background | Path | Mean |
|---|---|---|---|---|---|
| `web-b1` | 0.54 | 0.48 | 0.84 | 0.00 | 0.309 |
| `hand2-ft`: from `web-b1`, no weights, 4000 steps | 0.58 | 0.47 | 0.86 | 0.00 | 0.318 |
| `hand2-ftw`: + weights, 4000 steps | 0.57 | 0.47 | 0.85 | 0.08 | 0.330 |
| **`hand2-ftw8k`: + weights, 8000 steps (the app now)** | **0.58** | **0.48** | **0.85** | **0.10** | **0.336** |
| `hand3`: + 2000 more on the hand set ×5, stronger weights | 0.57 | 0.48 | 0.85 | 0.07 | 0.328 |

Starting from `web-b1` is what moved the wall (0.54 → 0.58); the weights are
what taught paths. `hand3` scored higher on its own validation photos but lower
on the test houses: five copies of 57 houses is enough to start memorising
them, so it was not used. On the demo house `hand2-ftw8k` keeps the roof clean,
covers the pale strip `web2-b1` and `hand-b1` left out, and cuts round the door
more tightly than `web-b1`, so `poc/serve.py` now uses it. Steps and plinths
still score 0: about 20 houses with a step is not enough.

## Looking twice: test-time augmentation

`predict.segment(..., **predict.TTA)` runs the model on the photo at three
sizes (768, 1024 and 1280 px on the long side) and on its mirror image, and
averages the class probabilities before choosing. No training, six passes
instead of one: 0.8 s a photo on the GPU. On the 25 test houses with
`hand2-ftw8k`:

| | Facade | Openings | Background | Path | Step | Mean |
|---|---|---|---|---|---|---|
| one pass | 0.58 | 0.48 | 0.85 | 0.10 | 0.00 | 0.336 |
| three sizes + mirror (the app) | 0.58 | 0.50 | 0.86 | 0.12 | 0.04 | 0.348 |

Paths and steps gain most: they are small at one size and clearer at another.
`training/score.py` prints this as the `tta` row, `predict.py --tta` does it
for one photo.

## A bigger test set, and what did not work

The test set grew from 25 to 37 hand-marked photos (`dataset/hand-test`), taken
from the 150 test photos as they come: a close-up of a brick shopfront, a villa
far off in a jungle, a house behind trees, a stone cottage under roses. Four
were left out (a sign, a Lego figure, a painting filter, a collage of prints).
On 37 photos (`tta` = the app's three sizes + mirror):

| | Facade | Openings | Path | Step | Mean |
|---|---|---|---|---|---|
| `web-b1` | 0.54 | 0.53 | 0.00 | 0.00 | 0.319 |
| **`hand2-ftw8k` (the app)** | **0.57** | **0.54** | **0.08** | **0.03** | **0.345** |
| `w5`: rare classes weighted ×5 | 0.56 | 0.53 | 0.13 | 0.07 | 0.357 |

Tried and dropped:
- **SegFormer-B2.** At batch 2 it fills 2.9 of the laptop's 4 GB and ran at a
  third of B1's speed (500 steps in 9 minutes). Not worth an evening of GPU.
- **More copies of the hand set** (`hand3`): it starts memorising 57 houses.

`training/gpu_guard.py` runs beside every training: it pauses training when
the GPU reaches 82 °C and resumes it at 72 °C (it paused once, at 82 °C, and
resumed 20 s later at 60 °C).

## Where the wall stops improving

`training/score.py` now also prints the wall the way the app paints it
(facade + plinth against everything else, with test-time augmentation), and
`training/compare.py` resamples the 37 test photos 2000 times to say whether a
difference between two models is real:

```sh
.venv\Scripts\python training/compare.py runs/hand2-ftw8k/best runs/new/best
```

| Tried after `hand2-ftw8k` | Wall | vs the app | Paths | Steps |
|---|---|---|---|---|
| **`hand2-ftw8k` (the app)** | **0.581** | | 0.08 | 0.03 |
| `web-b1`, the app before it | 0.554 | worse in all resamples | 0.00 | 0.00 |
| weights ×5 (`w5`) | 0.570 | not shown different | 0.13 | 0.07 |
| 77 hand houses, weights ×5 (`h77-w5`) | 0.569 | not shown different | 0.07 | 0.11 |
| 768 px crops, weights ×5 (`c768-w5`) | 0.550 | worse | **0.27** | **0.21** |
| 768 px crops, no weights (`c768`) | 0.556 | worse in 96% | 0.07 | 0.00 |
| web set relabelled by `hand2-ftw8k` (`st-w3`) | 0.568 | not shown different | 0.09 | 0.11 |
| `hand2-ftw8k` trained on, all new data (`ftw8k-plus`) | 0.565 | not shown different | 0.09 | 0.14 |
| removing specks from the mask afterwards | 0.584 | +0.003, not worth it | | |

The switch from `web-b1` to `hand2-ftw8k` was a real gain; nothing since has
moved the wall beyond what 37 photos can tell apart. Looking at the photos it
gets wrong says why: it paints **garden walls and a neighbour's house**, and
**window frames** in dark timber, and it misses **mossy green slate**. Those
take judgement about which wall belongs to the house, which web photos labelled
by other models cannot teach. Larger crops (more of the scene at once) teach
paths and steps much better (0.27 and 0.21), but cost the wall a little; that
model is the one to start from when the app learns to lay paths.

The next real step is labelled photos of the houses the company works on.

## Tests

```sh
.venv\Scripts\python -m unittest training/test_training.py -v
```

They train the smallest SegFormer for 60 steps on the practice set and check
that the loss falls, per-class IoU is written, the split is stable and never
overlaps, and the checkpoint segments a photo into valid class ids.

## Training on the GPU

`train.py` uses the GPU when the CUDA build of PyTorch is installed (see
https://pytorch.org/get-started/locally/) and trains in mixed precision. With
the CPU build everything still runs, too slowly for a real run.
