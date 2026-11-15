"""A four-photo practice dataset, built from the showcase houses' hand-marked surfaces.

    py -3 training/make_fixture.py              # -> runs/fixture/

Real labels only exist once Phase 2 is under way. Until then this gives the
pipeline something genuine to train on: the four showcase houses, whose walls
and paths were marked by hand for the proof of concept. Each surface outline
becomes its class; whatever the proof of concept keeps out of a surface
(windows, doors, pipes, plants in front of it) becomes class 7, the opening.

It is a test of the pipeline, not a dataset. Four photos teach a model nothing
general, but they are enough to see the loss fall, the score rise and a
checkpoint come out the other end.
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "poc", "tools"))
import build_showcase as bs  # noqa: E402

CLASS = {"wall": 1, "ground": 3}   # facade, path or driveway
OPENING = 7


def build(out=os.path.join(ROOT, "runs", "fixture")):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "dataset", "classes.json"), os.path.join(out, "classes.json"))
    for house in bs.HOUSES:
        img = cv2.imread(os.path.join(bs.SRC, house["file"]), cv2.IMREAD_COLOR)
        if house.get("crop"):
            x0, y0, x1, y1 = house["crop"]
            img = img[y0:y1, x0:x1].copy()
        h, w = img.shape[:2]
        label = np.zeros((h, w), np.uint8)
        for surface in house["surfaces"]:
            for part in surface["parts"]:
                area = np.zeros((h, w), np.uint8)
                bs.fill(area, part["poly"])
                inside = area > 127
                kept = bs.part_mask(img, part) > 127
                label[inside & kept] = CLASS[surface["kind"]]
                label[inside & ~kept] = OPENING
        key = "fixture_" + house["id"]
        cv2.imwrite(os.path.join(out, "images", key + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(out, "labels", key + ".png"), label)
        with open(os.path.join(out, "labels", key + ".json"), "w", encoding="utf-8") as f:
            json.dump({"image": key + ".jpg", "done": True, "source": "showcase hand-marking"}, f)
        counts = {int(k): int(v) for k, v in zip(*np.unique(label, return_counts=True))}
        print("%-20s %dx%d  %s" % (key, w, h, counts))
    return out


if __name__ == "__main__":
    print("wrote", build())
