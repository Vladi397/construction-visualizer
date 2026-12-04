"""Run a fine-tuned checkpoint on a photo: the step M4 puts in place of the hand-drawn mask.

    .venv\\Scripts\\python training/predict.py photo.jpg --run runs/first-run/best
    .venv\\Scripts\\python training/predict.py photo.jpg --run runs/first-run/best --overlay check.jpg

Writes a class-id PNG the size of the photo (same ids as dataset/classes.json),
and with --overlay a coloured preview for checking it by eye.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402


def load(run, device="cpu"):
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(run).to(device).eval()
    with open(os.path.join(run, "classes.json"), encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    return model, classes


TTA = {"scales": (0.75, 1.0, 1.25), "flip": True}  # what the app uses: +0.012 mean IoU on the 25 test houses


@torch.inference_mode()
def segment(model, rgb, long_side=1024, device="cpu", scales=(1.0,), flip=False):
    """Class ids for every pixel of a PIL image, at its own size. With several scales and/or flip,
    the class probabilities of every view are averaged before choosing (test-time augmentation)."""
    total = 0
    for k in scales:
        s = long_side * k / max(rgb.size)
        small = rgb.resize((round(rgb.width * s), round(rgb.height * s)), Image.BILINEAR)
        x = data.to_tensor(small)[None].to(device)
        for mirrored in ((False, True) if flip else (False,)):
            logits = model(pixel_values=x.flip(-1) if mirrored else x).logits
            logits = logits.flip(-1) if mirrored else logits
            logits = torch.nn.functional.interpolate(logits, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)
            total = total + logits.float().softmax(1)
    return total.argmax(1)[0].cpu().numpy().astype(np.uint8)


# The fine-tuned model learned walls from tightly cropped facades, so it has seen little sky, garden
# or street, and sometimes calls them wall. The model it started from (ADE20K, 150 everyday classes)
# knows those well, so it gets a veto: a pixel it calls one of these cannot be wall.
CONTEXT = "nvidia/segformer-b0-finetuned-ade-512-512"
NOT_WALL = {"sky", "tree", "grass", "plant", "flower", "palm", "field", "earth", "mountain", "water",
            "road", "sidewalk", "path", "floor", "dirt track", "fence", "car", "bus", "truck", "van",
            "bicycle", "person"}


def load_context(device="cpu"):
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(CONTEXT).to(device).eval()
    veto = [i for i, n in model.config.id2label.items() if n.split(",")[0].strip() in NOT_WALL]
    return model, veto


def veto(label, context_label, veto_ids, wall_ids, background=0):
    """Wall pixels the context model is sure are sky, plants, ground or vehicles become background."""
    out = label.copy()
    out[np.isin(label, wall_ids) & np.isin(context_label, veto_ids)] = background
    return out


def overlay(rgb, label, classes):
    a = np.asarray(rgb, np.float32).copy()
    for c in classes:
        if c["id"] == 0:
            continue
        m = label == c["id"]
        colour = np.array([int(c["colour"][i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        a[m] = a[m] * 0.45 + colour * 0.55
    return Image.fromarray(a.astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description="Segment a photo with a fine-tuned checkpoint")
    p.add_argument("image")
    p.add_argument("--run", required=True, help="a checkpoint folder written by train.py, e.g. runs/x/best")
    p.add_argument("--out", help="label PNG to write (default: next to the photo)")
    p.add_argument("--overlay", help="also write a coloured preview here")
    p.add_argument("--long-side", type=int, default=1024)
    p.add_argument("--tta", action="store_true", help="average three sizes and the mirror image, as the app does")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load(a.run, device)
    rgb = Image.open(a.image).convert("RGB")
    label = segment(model, rgb, a.long_side, device, **(TTA if a.tta else {}))
    out = a.out or os.path.splitext(a.image)[0] + ".label.png"
    Image.fromarray(label, "L").save(out)
    found = {c["name"]: round(float((label == c["id"]).mean()), 3) for c in classes if (label == c["id"]).any()}
    print("wrote", out, found)
    if a.overlay:
        overlay(rgb, label, classes).save(a.overlay)
        print("wrote", a.overlay)


if __name__ == "__main__":
    main()
