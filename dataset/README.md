# Phase 2 dataset

Where the photographs for the segmentation model live, from the raw files to
the labelled set the training pipeline reads.

```
dataset/
  raw/            drop photos here, in any folder structure        git-ignored
  images/         intake output: upright, de-duplicated, no GPS    git-ignored
  labels/         label maps and sidecars from the labelling tool  git-ignored
  manifest.json   where each image came from                       git-ignored
  classes.json    the class set, shared by the labeller and training
  intake.py       raw/ -> images/
```

**Photos and labels never go into git.** They show customers' houses, and the
originals carry the GPS position of each one. Only the code and the class set
are tracked.

## Getting photos in

Put the photos in `raw/`, in any folder structure, then:

```sh
py -3 dataset/intake.py --source archive       # photos from the company archive
py -3 dataset/intake.py D:/my-shots --source own
```

`--source` is recorded per image, so archive photos and your own captures can
be told apart later, for example to keep one source out of the test set.

Each photo is turned upright, checked for duplicates, scaled to 2048 px on its
long side and saved without any metadata. Running it again over the same
folder adds nothing. The report lists every near copy it dropped; if one is
wrong (two genuinely different shots that happen to look alike), rerun with
`--keep-near-duplicates`.

HEIC photos from iPhones need one extra package: `py -3 -m pip install pillow-heif`.
Without it they are listed as skipped, not silently lost.

## The classes

`classes.json` holds the class set from section 5 of the plan:

| Id | Class | Covers |
|---|---|---|
| 0 | Background | everything that is not a finishable surface |
| 1 | Facade | |
| 2 | Plinth | |
| 3 | Path or driveway | |
| 4 | Step | |
| 5 | Interior floor | |
| 6 | Interior wall | |
| 7 | Opening or obstacle | windows, doors, fixtures and planting |

A label map is a single-channel PNG the size of its image, holding these ids,
with 255 for pixels training should ignore.

## Tests

```sh
py -3 -m unittest dataset/test_intake.py -v
```

They check that GPS and all other metadata are gone from the output, that
orientation is applied, that exact and near copies are dropped, that nothing
is scaled up, and that a second run adds nothing.
