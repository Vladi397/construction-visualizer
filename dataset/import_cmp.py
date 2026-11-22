"""Import the CMP Facade Database as labelled training photos.

    py -3 dataset/import_cmp.py          # dataset/external/cmp/*.zip -> dataset/images, dataset/labels

The company archive is too small to train on, so the bulk of the training data
comes from a public, hand-labelled set: 606 rectified facades from cities
around the world (Tylecek and Sara, GCPR 2013), licensed CC BY-SA, which
requires attribution and the same licence for anything adapted from it.
Download the two zips from https://cmp.felk.cvut.cz/~tylecr1/facade/ into
dataset/external/cmp/ first.

Its 12 classes map onto ours with one rule: the facade is a facade, and
everything on it (windows, doors, balconies, blinds, shop fronts, cornices,
sills, mouldings, pillars, decoration) is class 7, because a stone cladding
never goes over any of those. Background stays background.

Each photo is written with done=True, so train.py picks it up and the labelling
tool shows it as finished. Running it again overwrites the same files.
"""
import io
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "external", "cmp")
SOURCE = "CMP Facade Database, Tylecek and Sara 2013, CC BY-SA"

# CMP label -> our class id (dataset/classes.json): 1 background, 2 facade, 3-12 things on the facade
LUT = np.full(256, 255, np.uint8)
LUT[1], LUT[2] = 0, 1
LUT[3:13] = 7


def main(src=SRC, data=HERE):
    zips = sorted(f for f in os.listdir(src) if f.endswith(".zip")) if os.path.isdir(src) else []
    if not zips:
        sys.exit("no zips in %s; download them from https://cmp.felk.cvut.cz/~tylecr1/facade/" % src)
    images, labels = os.path.join(data, "images"), os.path.join(data, "labels")
    os.makedirs(images, exist_ok=True)
    os.makedirs(labels, exist_ok=True)
    n = 0
    for zname in zips:
        z = zipfile.ZipFile(os.path.join(src, zname))
        for name in sorted(z.namelist()):
            if not name.endswith(".jpg"):
                continue
            stem = os.path.splitext(os.path.basename(name))[0]          # cmp_b0001
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            lab = LUT[np.asarray(Image.open(io.BytesIO(z.read(name[:-4] + ".png"))))]
            assert lab.shape == (img.height, img.width), stem
            img.save(os.path.join(images, stem + ".jpg"), "JPEG", quality=92)
            Image.fromarray(lab, "L").save(os.path.join(labels, stem + ".png"))
            with open(os.path.join(labels, stem + ".json"), "w", encoding="utf-8") as f:
                json.dump({"image": stem + ".jpg", "done": True, "source": SOURCE, "parts": [], "seconds": 0}, f)
            n += 1
    print("imported %d CMP facades into %s" % (n, data))


if __name__ == "__main__":
    main()
