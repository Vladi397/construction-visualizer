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

## Tests

```sh
.venv\Scripts\python -m unittest training/test_training.py -v
```

They train the smallest SegFormer for 60 steps on the practice set and check
that the loss falls, per-class IoU is written, the split is stable and never
overlaps, and the checkpoint segments a photo into valid class ids.

## Training on the GPU

The PyTorch in `.venv` is the CPU build, so everything above runs on the CPU:
enough to check the pipeline, too slow for a real run. A real run needs the
CUDA build of PyTorch (see https://pytorch.org/get-started/locally/). After
that, nothing changes: `train.py` picks the GPU up by itself and trains in
mixed precision.
