"""The Phase 2 labelling tool: SAM 2 draws the outline, a person assigns the class.

    .venv\\Scripts\\python labeller/server.py            # then open http://localhost:8010

Serves labeller/index.html and a small JSON API over dataset/images. SAM 2 encodes
each photo once (about 3 s on this laptop's CPU) and then answers every click from
that cached encoding in a fraction of a second, which is what makes clicking faster
than drawing. Labels are written to dataset/labels/ as a class-id PNG per image plus
a JSON sidecar recording the prompts used and the time spent.

Standard library HTTP on purpose: nothing to install beyond what the benchmark
already needed, and it only ever listens on 127.0.0.1.
"""
import argparse
import base64
import collections
import io
import json
import os
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
PHOTO_EXT = (".jpg", ".jpeg", ".png")


class Sam:
    """SAM 2 behind a lock, with the per-photo encoding cached for the last few photos."""

    def __init__(self, repo, device):
        self.repo, self.device = repo, device
        self.state, self.error = "loading", None
        self.lock = threading.Lock()
        self.cache = collections.OrderedDict()   # image id -> (embeddings, original_sizes)
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            import torch
            import transformers as tf
            self.torch = torch
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = tf.Sam2Model.from_pretrained(self.repo).to(self.device).eval()
            self.proc = tf.Sam2Processor.from_pretrained(self.repo)
            self.state = "ready"
        except Exception as e:  # noqa: BLE001  (reported to the page, not fatal to the server)
            self.state, self.error = "error", "%s: %s" % (type(e).__name__, e)

    def _encode(self, key, path):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        rgb = np.array(Image.open(path).convert("RGB"))
        inputs = self.proc(images=rgb, return_tensors="pt")
        emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        self.cache[key] = (emb, inputs["original_sizes"])
        while len(self.cache) > 4:
            self.cache.popitem(last=False)
        return self.cache[key]

    def encode(self, key, path):
        with self.lock, self.torch.inference_mode():
            t = time.time()
            self._encode(key, path)
            return round((time.time() - t) * 1000)

    def predict(self, key, path, points, labels, box):
        # Grad mode is per thread: switching it off in the loading thread does nothing for the
        # request threads, so every call from a request runs under inference_mode.
        with self.lock, self.torch.inference_mode():
            emb, orig = self._encode(key, path)
            kw = {}
            if points:
                kw["input_points"] = [[[[float(x), float(y)] for x, y in points]]]
                kw["input_labels"] = [[[int(v) for v in labels]]]
            if box:
                kw["input_boxes"] = [[[float(v) for v in box]]]
            p = self.proc(original_sizes=orig, return_tensors="pt", **kw)
            args = {k: p[k].to(self.device) for k in ("input_points", "input_labels", "input_boxes") if k in p}
            # One lone click is ambiguous (a pane, the window, the wall), so ask for three
            # candidates; once there are more clicks or a box, one answer is better.
            multi = len(points) == 1 and not box
            out = self.model(image_embeddings=emb, multimask_output=multi, **args)
            masks = self.proc.post_process_masks(out.pred_masks.cpu(), orig)[0][0].numpy()
            scores = out.iou_scores.cpu().numpy().reshape(-1)
        order = np.argsort(-scores)
        return [masks[i] for i in order], [round(float(scores[i]), 3) for i in order]


def png_b64(mask):
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, "PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class App:
    def __init__(self, data, sam):
        self.images_dir = os.path.join(data, "images")
        self.labels_dir = os.path.join(data, "labels")
        self.classes_path = os.path.join(data, "classes.json")
        os.makedirs(self.labels_dir, exist_ok=True)
        with open(self.classes_path, encoding="utf-8") as f:
            classes = json.load(f)
        self.valid = {c["id"] for c in classes["classes"]} | {classes["ignore_index"]}
        self.sam = sam

    def image_path(self, key):
        for ext in PHOTO_EXT:
            p = os.path.join(self.images_dir, key + ext)
            if os.path.exists(p):
                return p
        return None

    def meta(self, key):
        p = os.path.join(self.labels_dir, key + ".json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def images(self):
        out = []
        for name in sorted(os.listdir(self.images_dir)):
            key, ext = os.path.splitext(name)
            if ext.lower() not in PHOTO_EXT or not ID.match(key):
                continue
            m = self.meta(key) or {}
            out.append({"id": key, "done": bool(m.get("done")), "seconds": m.get("seconds", 0),
                        "parts": len(m.get("parts", [])), "labelled": bool(m)})
        return out

    def load_label(self, key):
        p = os.path.join(self.labels_dir, key + ".png")
        if not os.path.exists(p):
            return None
        a = np.asarray(Image.open(p))
        return {"w": a.shape[1], "h": a.shape[0], "data": base64.b64encode(a.tobytes()).decode("ascii"),
                "meta": self.meta(key)}

    def save_label(self, key, body):
        path = self.image_path(key)
        with Image.open(path) as im:
            w, h = im.size
        a = np.frombuffer(base64.b64decode(body["data"]), np.uint8)
        if a.size != w * h:
            raise ValueError("label is %d pixels, image is %dx%d" % (a.size, w, h))
        bad = set(np.unique(a).tolist()) - self.valid
        if bad:
            raise ValueError("unknown class ids in label: %s" % sorted(bad))
        a = a.reshape(h, w)
        meta = dict(body.get("meta") or {})
        meta.update(image=os.path.basename(path), size=[w, h], updated=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    pixels={str(int(c)): int(n) for c, n in zip(*np.unique(a, return_counts=True))})
        # Write to temporary files first, so a crash mid-save never leaves half a label.
        png, side = os.path.join(self.labels_dir, key + ".png"), os.path.join(self.labels_dir, key + ".json")
        Image.fromarray(a, "L").save(png + ".tmp", "PNG")
        with open(side + ".tmp", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        os.replace(png + ".tmp", png)
        os.replace(side + ".tmp", side)
        return {"saved": key, "pixels": meta["pixels"]}


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per prediction is noise
            pass

        def send(self, code, body, ctype="application/json"):
            if not isinstance(body, (bytes, bytearray)):
                body = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def file(self, path, ctype):
            with open(path, "rb") as f:
                self.send(200, f.read(), ctype)

        def key(self, prefix):
            k = self.path[len(prefix):].split("?")[0]
            if not ID.match(k):
                raise KeyError(k)
            return k

        def body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            try:
                if self.path in ("/", "/index.html"):
                    return self.file(os.path.join(HERE, "index.html"), "text/html; charset=utf-8")
                if self.path == "/api/classes":
                    return self.file(app.classes_path, "application/json")
                if self.path == "/api/status":
                    s = app.sam
                    return self.send(200, {"model": s.state, "repo": s.repo, "device": s.device, "error": s.error})
                if self.path == "/api/images":
                    return self.send(200, app.images())
                if self.path.startswith("/img/"):
                    p = app.image_path(self.key("/img/"))
                    return self.file(p, "image/jpeg") if p else self.send(404, {"error": "no such image"})
                if self.path.startswith("/api/label/"):
                    # Not labelled yet is the normal state of a new photo, so not an error.
                    return self.send(200, app.load_label(self.key("/api/label/")) or {"data": None})
                self.send(404, {"error": "not found"})
            except KeyError:
                self.send(400, {"error": "bad image id"})

        def do_POST(self):
            try:
                if self.path.startswith("/api/save/"):
                    return self.send(200, app.save_label(self.key("/api/save/"), self.body()))
                if self.path.startswith("/api/encode/") or self.path.startswith("/api/predict/"):
                    prefix = "/api/encode/" if "encode" in self.path else "/api/predict/"
                    k = self.key(prefix)
                    p = app.image_path(k)
                    if not p:
                        return self.send(404, {"error": "no such image"})
                    if app.sam.state != "ready":
                        return self.send(503, {"error": "model " + app.sam.state, "detail": app.sam.error})
                    if prefix == "/api/encode/":
                        return self.send(200, {"ms": app.sam.encode(k, p)})
                    b = self.body()
                    t = time.time()
                    masks, scores = app.sam.predict(k, p, b.get("points", []), b.get("labels", []), b.get("box"))
                    return self.send(200, {"masks": [png_b64(m) for m in masks], "scores": scores,
                                           "ms": round((time.time() - t) * 1000)})
                self.send(404, {"error": "not found"})
            except KeyError:
                self.send(400, {"error": "bad image id"})
            except (ValueError, json.JSONDecodeError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001  (answer the page instead of dropping the connection)
                self.send(500, {"error": "%s: %s" % (type(e).__name__, e)})

    return Handler


def main():
    p = argparse.ArgumentParser(description="SAM 2 assisted labelling tool")
    p.add_argument("--data", default=os.path.join(ROOT, "dataset"), help="folder holding images/, labels/ and classes.json")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    a = p.parse_args()
    app = App(a.data, Sam(a.model, a.device))
    n = len(app.images())
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app))
    print("labelling %d images in %s" % (n, os.path.join(a.data, "images")))
    print("open http://localhost:%d   (Ctrl+C to stop; the model loads in the background)" % a.port, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
