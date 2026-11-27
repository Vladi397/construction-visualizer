"""Label photos automatically, so houses nobody has marked yet can still be trained on.

    .venv\\Scripts\\python training/pseudo_label.py dataset/web --overlays runs/web-check

Three existing models label each photo together, and a model trained on the
result learns all three at once:

- the fine-tuned checkpoint (--run): facade, plinth and openings
- its context veto (predict.veto): sky, plants, ground and vehicles are not wall
- CLIPSeg, asked for "roof": roofs are not wall. Neither model above knows
  roofs, and roofs are the mistake the app makes most on real houses.

Pixels the fine-tuned model is unsure about become 255, which training ignores,
so the new model is not taught the old one's guesses. A web search for houses
also finds graffiti, wall art and living rooms, so a photo only gets a label
when the context model sees sky and a building in it (an outdoor house shot)
and at least --min-wall of it comes out wall.

Labels are marked "auto": true. They are good enough to teach roofs; they are
not a replacement for hand-checked labels, and are never scored as if they were.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # noqa: E402
import predict  # noqa: E402

ROOT = os.path.dirname(HERE)
ROOF_MODEL = "CIDAS/clipseg-rd64-refined"
WALL = {"facade", "plinth"}


@torch.inference_mode()
def confident_label(model, rgb, device, min_conf, long_side=1024):
    s = long_side / max(rgb.size)
    small = rgb.resize((round(rgb.width * s), round(rgb.height * s)), Image.BILINEAR)
    logits = model(pixel_values=data.to_tensor(small)[None].to(device)).logits
    logits = torch.nn.functional.interpolate(logits, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)
    conf, label = logits.softmax(1)[0].max(0)
    label = label.cpu().numpy().astype(np.uint8)
    return label, conf.cpu().numpy() >= min_conf


@torch.inference_mode()
def roof(clip, proc, rgb, device, threshold):
    inputs = proc(text=["roof"], images=[rgb], return_tensors="pt").to(device)
    logits = clip(**inputs).logits
    prob = torch.sigmoid(logits.reshape(1, 1, *logits.shape[-2:]))
    prob = torch.nn.functional.interpolate(prob, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy() > threshold


def combine(label, sure, scene, roof_mask, veto_ids, wall_ids):
    """The three teachers' answers as one training label: vetoed and roof wall becomes background, unsure becomes 255."""
    out = predict.veto(label, scene, veto_ids, wall_ids)
    out[np.isin(out, wall_ids) & roof_mask] = 0
    out[~sure] = 255
    return out


def label_photo(rgb, models, a):
    model, context, veto_ids, wall_ids, clip, proc, device = models
    label, sure = confident_label(model, rgb, device, a.min_confidence)
    scene = predict.segment(context, rgb, device=device)
    return combine(label, sure, scene, roof(clip, proc, rgb, device, a.roof_threshold), veto_ids, wall_ids), scene


def main(argv=None):
    p = argparse.ArgumentParser(description="Label photos automatically with the fine-tuned, context and roof models")
    p.add_argument("data", help="a folder with images/; labels/ and classes.json are written beside it")
    p.add_argument("--run", default=os.path.join(ROOT, "runs", "cmp-b1", "best"))
    p.add_argument("--min-confidence", type=float, default=0.7)
    p.add_argument("--roof-threshold", type=float, default=0.4)
    p.add_argument("--min-wall", type=float, default=0.05)
    p.add_argument("--min-sky", type=float, default=0.02)
    p.add_argument("--min-building", type=float, default=0.15)
    p.add_argument("--overlays", help="also write a coloured preview of each label here, to check by eye")
    p.add_argument("--limit", type=int, default=0, help="only the first N photos, to try the settings")
    a = p.parse_args(argv)

    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = predict.load(a.run, device)
    context, veto_ids = predict.load_context(device)
    clip = CLIPSegForImageSegmentation.from_pretrained(ROOF_MODEL).to(device).eval()
    proc = CLIPSegProcessor.from_pretrained(ROOF_MODEL)
    wall_ids = [c["id"] for c in classes if c["name"] in WALL]
    models = (model, context, veto_ids, wall_ids, clip, proc, device)
    names_of = {i: n.split(",")[0].strip() for i, n in context.config.id2label.items()}
    sky = [i for i, n in names_of.items() if n == "sky"]
    building = [i for i, n in names_of.items() if n in ("building", "house")]

    images, labels = os.path.join(a.data, "images"), os.path.join(a.data, "labels")
    os.makedirs(labels, exist_ok=True)
    shutil.copy(os.path.join(a.run, "classes.json"), os.path.join(a.data, "classes.json"))
    if a.overlays:
        os.makedirs(a.overlays, exist_ok=True)
    names = sorted(n for n in os.listdir(images) if n.lower().endswith((".jpg", ".jpeg", ".png")))
    kept = 0
    for i, name in enumerate(names[:a.limit or None]):
        key = os.path.splitext(name)[0]
        rgb = Image.open(os.path.join(images, name)).convert("RGB")
        label, scene = label_photo(rgb, models, a)
        wall = float(np.isin(label, wall_ids).mean())
        outdoor = np.isin(scene, sky).mean() >= a.min_sky and np.isin(scene, building).mean() >= a.min_building
        if wall < a.min_wall or not outdoor:
            print("%4d %-12s skipped: %s" % (i + 1, key, "%.0f%% wall" % (wall * 100) if outdoor else "not a house outside"),
                  flush=True)
            for ext in (".png", ".json"):  # a label from an earlier run with other settings goes too
                if os.path.exists(os.path.join(labels, key + ext)):
                    os.remove(os.path.join(labels, key + ext))
            continue
        Image.fromarray(label, "L").save(os.path.join(labels, key + ".png"))
        with open(os.path.join(labels, key + ".json"), "w", encoding="utf-8") as f:
            json.dump({"image": name, "done": True, "auto": True, "teachers": [a.run, predict.CONTEXT, ROOF_MODEL],
                       "wall": round(wall, 3), "ignored": round(float((label == 255).mean()), 3)}, f)
        if a.overlays:
            predict.overlay(rgb, np.where(label == 255, 0, label), classes).save(os.path.join(a.overlays, key + ".jpg"))
        kept += 1
        print("%4d %-12s %.0f%% wall, %.0f%% unsure" % (i + 1, key, wall * 100, (label == 255).mean() * 100), flush=True)
    print("labelled %d of %d photos in %s" % (kept, len(names[:a.limit or None]), labels))


if __name__ == "__main__":
    main()
