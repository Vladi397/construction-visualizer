"""Reading labelled photos for fine-tuning: which ones, which split, and what each sample looks like."""
import hashlib
import json
import os
import random

import numpy as np
import torch
from PIL import Image

# SegFormer was pre-trained on ImageNet-normalised input; fine-tuning keeps that.
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_classes(data_dir):
    with open(os.path.join(data_dir, "classes.json"), encoding="utf-8") as f:
        c = json.load(f)
    return c["classes"], c["ignore_index"]


def labelled(data_dir, include_unfinished=False):
    """(id, image path, label path) for every photo the labelling tool marked done."""
    images, labels = os.path.join(data_dir, "images"), os.path.join(data_dir, "labels")
    out = []
    if not os.path.isdir(labels):
        return out
    for name in sorted(os.listdir(labels)):
        key, ext = os.path.splitext(name)
        if ext != ".json":
            continue
        with open(os.path.join(labels, name), encoding="utf-8") as f:
            meta = json.load(f)
        if not (meta.get("done") or include_unfinished):
            continue
        img = os.path.join(images, meta.get("image", key + ".jpg"))
        lab = os.path.join(labels, key + ".png")
        if os.path.exists(img) and os.path.exists(lab):
            out.append((key, img, lab))
    return out


def split(pairs, val_fraction=0.15):
    """Hold out photos by a hash of their id, not by shuffling.

    A photo's side of the split never changes as more photos are labelled, so a
    validation score from last week and one from today are measured on the same
    photos plus the new ones, never on photos the model has since trained on.
    """
    def bucket(key):
        return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    val = [p for p in pairs if bucket(p[0]) < val_fraction]
    train = [p for p in pairs if bucket(p[0]) >= val_fraction]
    if not val and len(pairs) > 1:  # a tiny set would otherwise have nothing to measure on
        first = min(pairs, key=lambda p: bucket(p[0]))
        val, train = [first], [p for p in pairs if p is not first]
    if not train and len(val) > 1:  # and the other way round: something has to be left to train on
        train = [val.pop()]
    return train, val


def to_tensor(rgb):
    a = (np.asarray(rgb, np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class Train(torch.utils.data.Dataset):
    """Random scale, crop, flip and a little colour change: the photos vary far more than 500 of them show."""

    def __init__(self, pairs, crop=512, scale=(0.5, 1.5), ignore=255, long_side=1024):
        self.pairs, self.crop, self.scale, self.ignore, self.long_side = pairs, crop, scale, ignore, long_side

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        _, ip, lp = self.pairs[i]
        img, lab = Image.open(ip).convert("RGB"), Image.open(lp)
        # Work at a fixed size first, so the random scale means the same thing for a 2048 px
        # archive photo and a 1125 px phone photo.
        s = self.long_side / max(img.size) * random.uniform(*self.scale)
        size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
        img, lab = img.resize(size, Image.BILINEAR), lab.resize(size, Image.NEAREST)
        a, b = np.asarray(img), np.asarray(lab)

        c = self.crop
        ph, pw = max(0, c - a.shape[0]), max(0, c - a.shape[1])
        if ph or pw:  # pad small images; the padding is ignored by the loss
            a = np.pad(a, ((0, ph), (0, pw), (0, 0)))
            b = np.pad(b, ((0, ph), (0, pw)), constant_values=self.ignore)
        y, x = random.randint(0, a.shape[0] - c), random.randint(0, a.shape[1] - c)
        a, b = a[y:y + c, x:x + c], b[y:y + c, x:x + c]
        if random.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        a = a.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
        a = np.clip(a, 0, 255).astype(np.uint8)
        return to_tensor(a), torch.from_numpy(b.astype(np.int64).copy())


class Val(torch.utils.data.Dataset):
    """Whole photos at a fixed long side; the label stays full size, so the score is measured on it."""

    def __init__(self, pairs, long_side=1024):
        self.pairs, self.long_side = pairs, long_side

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        key, ip, lp = self.pairs[i]
        img = Image.open(ip).convert("RGB")
        s = self.long_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
        return key, to_tensor(img), torch.from_numpy(np.asarray(Image.open(lp)).astype(np.int64))
