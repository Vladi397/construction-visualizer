"""Mark photos from a written list of marks instead of mouse clicks: the labelling tool without the page.

    .venv\\Scripts\\python labeller/mark.py grid  dataset/hand photo_011 photo_016   # photos with a coordinate grid
    .venv\\Scripts\\python labeller/mark.py apply dataset/hand marks.json            # marks -> labels + overlays

Coordinates are 0-1000 across and down each photo, read off the grid. A marks
file maps photo ids to layers, painted in order, so a later layer wins:

    {"photo_011": [
        {"c": "facade", "poly": [[0, 180], [1000, 180], [1000, 830], [0, 830]]},
        {"c": "exclusion", "sam": [[115, 230, 330, 840], [450, 300, 625, 630]]},
        {"c": "facade", "box": [0, 180, 1000, 830], "pos": [[500, 700]], "neg": [[500, 50]]}
    ]}

"poly" fills a polygon exactly as written, "rects" a list of rectangles; "sam" asks SAM 2 for the object in
each box; "box" with "pos"/"neg" points asks SAM 2 for one region. Classes
come from dataset/classes.json, plus "unsure" (255, ignored in training).
Labels go to <data>/labels like the labelling tool's, and every label gets an
overlay in <data>/check/ with the grid on it, to be looked at before it counts.
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from server import Sam  # noqa: E402

ROOT = os.path.dirname(HERE)
with open(os.path.join(ROOT, "dataset", "classes.json"), encoding="utf-8") as f:
    CLASSES = json.load(f)["classes"]
IDS = {c["name"]: c["id"] for c in CLASSES} | {"unsure": 255}
COLOURS = {c["id"]: tuple(int(c["colour"][i:i + 2], 16) for i in (1, 3, 5)) for c in CLASSES} | {255: (255, 0, 255)}


def grid(img, step=100):
    im = img.convert("RGB").resize((1000, 1000))  # square, so a pixel on screen is a grid unit whatever the photo's shape
    d = ImageDraw.Draw(im)
    for v in range(0, 1001, step):
        x, y = v * (im.width - 1) / 1000, v * (im.height - 1) / 1000
        d.line([(x, 0), (x, im.height)], fill=(0, 255, 255), width=1)
        d.line([(0, y), (im.width, y)], fill=(0, 255, 255), width=1)
        d.text((x + 2, 2), str(v), fill=(255, 255, 0))
        d.text((2, y + 2), str(v), fill=(255, 255, 0))
    return im


def px(pt, w, h):
    return [pt[0] * (w - 1) / 1000, pt[1] * (h - 1) / 1000]


def paint(label, layer, sam, key, path):
    h, w = label.shape
    cid = IDS[layer["c"]]
    if "poly" in layer:
        m = Image.new("L", (w, h))
        ImageDraw.Draw(m).polygon([tuple(px(p, w, h)) for p in layer["poly"]], fill=1)
        label[np.asarray(m, bool)] = cid
    for x0, y0, x1, y1 in layer.get("rects", []):
        m = Image.new("L", (w, h))
        ImageDraw.Draw(m).rectangle([tuple(px((x0, y0), w, h)), tuple(px((x1, y1), w, h))], fill=1)
        label[np.asarray(m, bool)] = cid
    for b in layer.get("sam", []):
        masks, _ = sam.predict(key, path, [], [], px(b[:2], w, h) + px(b[2:], w, h))
        label[masks[0] > 0] = cid
    if "box" in layer or "pos" in layer:
        pts = [px(p, w, h) for p in layer.get("pos", []) + layer.get("neg", [])]
        lab = [1] * len(layer.get("pos", [])) + [0] * len(layer.get("neg", []))
        box = px(layer["box"][:2], w, h) + px(layer["box"][2:], w, h) if "box" in layer else None
        masks, _ = sam.predict(key, path, pts, lab, box)
        label[masks[0] > 0] = cid


def overlay(img, label):
    a = np.asarray(img.convert("RGB"), np.float32).copy()
    for cid, col in COLOURS.items():
        if cid:
            m = label == cid
            a[m] = a[m] * 0.4 + np.array(col, np.float32) * 0.6
    return grid(Image.fromarray(a.astype(np.uint8)))


def image_path(data, key):
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(data, "images", key + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(key)


def apply(data, marks_file):
    with open(marks_file, encoding="utf-8") as f:
        marks = json.load(f)
    sam = Sam("facebook/sam2.1-hiera-tiny", "auto")
    while sam.state == "loading":
        time.sleep(0.2)
    if sam.state != "ready":
        sys.exit(sam.error)
    os.makedirs(os.path.join(data, "labels"), exist_ok=True)
    os.makedirs(os.path.join(data, "check"), exist_ok=True)
    for key, layers in marks.items():
        path = image_path(data, key)
        img = Image.open(path)
        label = np.zeros((img.height, img.width), np.uint8)
        for layer in layers:
            paint(label, layer, sam, key, path)
        Image.fromarray(label, "L").save(os.path.join(data, "labels", key + ".png"))
        with open(os.path.join(data, "labels", key + ".json"), "w", encoding="utf-8") as f:
            json.dump({"image": os.path.basename(path), "done": True, "source": "hand-marked, SAM 2 assisted",
                       "marks": layers}, f)
        overlay(img, label).save(os.path.join(data, "check", key + ".jpg"), quality=85)
        print(key, {n: round(float((label == i).mean()), 3) for n, i in IDS.items() if (label == i).any()})


def sheet(paths, out, cols=2):
    tiles = [Image.open(p) for p in paths]
    w, h = max(t.width for t in tiles), max(t.height for t in tiles)
    s = Image.new("RGB", (w * cols, h * ((len(tiles) + cols - 1) // cols)), "white")
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * w, (i // cols) * h))
    s.save(out, quality=85)


if __name__ == "__main__":
    cmd, data = sys.argv[1], sys.argv[2]
    if cmd == "grid":
        os.makedirs(os.path.join(data, "check"), exist_ok=True)
        outs = []
        for key in sys.argv[3:]:
            out = os.path.join(data, "check", key + ".grid.jpg")
            grid(Image.open(image_path(data, key))).save(out, quality=85)
            outs.append(out)
        sheet(outs, os.path.join(data, "check", "_grid.jpg"))
    elif cmd == "apply":
        apply(data, sys.argv[3])
        with open(sys.argv[3], encoding="utf-8") as f:
            sheet([os.path.join(data, "check", k + ".jpg") for k in json.load(f)], os.path.join(data, "check", "_check.jpg"))
