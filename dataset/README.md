# Phase 2 dataset

Where the photographs for the segmentation model live, from the raw files to
the labelled set the training pipeline reads.

```
dataset/
  raw/            drop photos here, in any folder structure        git-ignored
  images/         intake output: upright, de-duplicated, no GPS    git-ignored
  labels/         label maps and sidecars from the labelling tool  git-ignored
  manifest.json   where each image came from                       git-ignored
  external/cmp/   the CMP Facade zips                              git-ignored
  demo/           openly licensed house photos, with credits.json  git-ignored
  classes.json    the class set, shared by the labeller and training
  intake.py       raw/ -> images/
  import_cmp.py   external/cmp/ -> images/ and labels/, labelled
  fetch_photos.py   openly licensed house photos -> demo/, for trying the app
```

**Photos and labels never go into git.** They show customers' houses, and the
originals carry the GPS position of each one. Only the code and the class set
are tracked.

## Public training data: the CMP Facade Database

The company archive is too small to train on, so the bulk of the training data
is the [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/): 606
hand-labelled, rectified facades (Tylecek and Sara, GCPR 2013), licensed
**CC BY-SA**. That licence requires attribution, and applies to anything adapted
from it, including these converted labels.

```sh
# download CMP_facade_DB_base.zip and CMP_facade_DB_extended.zip into dataset/external/cmp/
py -3 dataset/import_cmp.py
```

Its classes map onto ours with one rule: facade stays facade, and everything on
it (windows, doors, balconies, blinds, shop fronts, cornices, sills, mouldings,
pillars, decoration) becomes class 7, because a cladding never covers any of
them. Each photo arrives marked done, so training picks it up.

## Photos to try the app on

```sh
py -3 dataset/fetch_photos.py 40
```

Fetches house photos through Openverse, from Flickr, whose licence allows
commercial reuse (CC BY, CC BY-SA, CC0, public domain) into `demo/`, with the author, licence and source
page of each in `demo/credits.json`. Those licences require that credit when a
photo is shown. They are "before" photos for the editor, not training data.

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
