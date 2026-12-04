"""Is a new checkpoint really better at the wall than the current one, or is it noise?

    .venv\\Scripts\\python training/compare.py runs/hand2-ftw8k/best runs/new/best [more runs...]

Scores the wall the way the app paints it (facade + plinth, test-time augmentation)
on every photo of dataset/hand-test, then resamples the photos 2000 times. For each
run after the first it prints the difference from the first, a 95% interval, and how
often it came out ahead. With a few dozen test photos, an interval that crosses zero
means: not shown to be different.
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import predict  # noqa: E402

WALL = ("facade", "plinth")


def per_photo(run, pairs, device):
    """(intersection, union) of the wall for every photo."""
    model, classes = predict.load(run, device)
    wall = [c["id"] for c in classes if c["name"] in WALL]
    rows = []
    for _, ip, lp in pairs:
        rgb = Image.open(ip).convert("RGB")
        gt = np.asarray(Image.open(lp))
        keep = gt != 255
        p = np.isin(predict.segment(model, rgb, device=device, **predict.TTA), wall)[keep]
        g = np.isin(gt, wall)[keep]
        rows.append(((p & g).sum(), (p | g).sum()))
    return np.array(rows, float)


def bootstrap(base, other, n=2000, seed=0):
    """Pooled-IoU differences (other - base) over n resamples of the photos."""
    idx = np.random.default_rng(seed).integers(0, len(base), (n, len(base)))
    return other[idx, 0].sum(1) / other[idx, 1].sum(1) - base[idx, 0].sum(1) / base[idx, 1].sum(1)


def main(runs, folder="dataset/hand-test", device="cuda"):
    same = np.array([[3, 4], [1, 2], [5, 5]], float)
    assert abs(bootstrap(same, same).max()) < 1e-12  # a run against itself never differs
    pairs = data.labelled(folder)
    stats = {r: per_photo(r, pairs, device) for r in runs}
    base = stats[runs[0]]
    print("%d photos in %s" % (len(pairs), folder))
    print("%-28s wall %.3f" % (runs[0], base[:, 0].sum() / base[:, 1].sum()))
    for r in runs[1:]:
        s = stats[r]
        d = bootstrap(base, s)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print("%-28s wall %.3f  diff %+.3f  95%% [%+.3f, %+.3f]  ahead in %d%% of resamples" % (
            r, s[:, 0].sum() / s[:, 1].sum(), d.mean(), lo, hi, 100 * (d > 0).mean()), flush=True)


if __name__ == "__main__":
    import torch
    main(sys.argv[1:], device="cuda" if torch.cuda.is_available() else "cpu")
