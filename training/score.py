"""Score checkpoints on a hand-labelled folder, with and without the context veto.

    .venv\\Scripts\\python training/score.py dataset/hand-test runs/cmp-b1/best runs/web-b1/best

Prints per-class IoU for each checkpoint, on its own, with predict.veto, and with
the test-time augmentation poc/serve.py uses (predict.TTA). Pixels marked unsure (255) are not scored.
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import predict  # noqa: E402
import train  # noqa: E402

WALL = {"facade", "plinth"}


def main(folder, runs, device="cuda"):
    pairs = data.labelled(folder)
    context, veto_ids = predict.load_context(device)
    print("%d photos in %s" % (len(pairs), folder))
    for run in runs:
        model, classes = predict.load(run, device)
        wall = [c["id"] for c in classes if c["name"] in WALL]
        n = len(classes)
        conf = {k: np.zeros((n, n), np.int64) for k in ("alone", "veto", "tta")}
        app = np.zeros((2, 2), np.int64)  # wall or not, as the app paints it
        for _, ip, lp in pairs:
            rgb = Image.open(ip).convert("RGB")
            gt = np.asarray(Image.open(lp)).astype(np.int64)
            raw = predict.segment(model, rgb, device=device)
            vetoed = predict.veto(raw, predict.segment(context, rgb, device=device), veto_ids, wall)
            tta = predict.segment(model, rgb, device=device, **predict.TTA)
            for k, p in (("alone", raw), ("veto", vetoed), ("tta", tta)):
                conf[k] += train.confusion(p.astype(np.int64), gt, n, 255)
            keep = gt != 255
            app += train.confusion(np.isin(tta, wall)[keep].astype(np.int64), np.isin(gt, wall)[keep].astype(np.int64), 2, 255)
        for k, c in conf.items():
            per, miou = train.scores(c, classes)
            shown = "  ".join("%s %.2f" % (name, v) for name, v in per.items() if v is not None)
            print("%-28s %-5s mean %.3f | %s" % (os.path.relpath(run), k, miou, shown), flush=True)
        print("%-28s wall  IoU %.3f  (facade + plinth vs the rest, as the app paints it)" % (
            os.path.relpath(run), app[1, 1] / (app[1, 1] + app[0, 1] + app[1, 0])), flush=True)


if __name__ == "__main__":
    import torch
    main(sys.argv[1], sys.argv[2:], "cuda" if torch.cuda.is_available() else "cpu")
