"""The editor with automatic wall detection: milestone M4.

    .venv\\Scripts\\python poc/serve.py                    # then open http://localhost:8000
    .venv\\Scripts\\python poc/serve.py --run runs/cmp-b1/best      # the earlier model

Serves this folder as it is, so the editor, the showcase and every link into them
keep working, and adds one endpoint the editor's Find the wall button calls:

    POST /api/segment   a photo in, the wall out as a PNG whose alpha is the mask

The wall is everything the fine-tuned model labels facade or plinth, minus what
the context model is sure is sky, plants, ground or a vehicle (predict.veto).
Windows, doors and everything else on the facade are its class 7, so they are
already left out. Only listens on 127.0.0.1.
"""
import argparse
import functools
import io
import json
import os
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, UnidentifiedImageError

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "training"))
import predict  # noqa: E402

WALL = {"facade", "plinth"}
MAX_UPLOAD = 30 * 2**20


def handler(model, context, veto_ids, wall_ids, device):
    lock = threading.Lock()  # one GPU, one photo at a time

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def error(self, code, msg):
            self.reply(code, json.dumps({"error": msg}).encode(), "application/json")

        def do_POST(self):
            if self.path != "/api/segment":
                return self.error(404, "not found")
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_UPLOAD:
                return self.error(413, "send one photo of at most 30 MB")
            try:
                rgb = Image.open(io.BytesIO(self.rfile.read(n))).convert("RGB")
            except (UnidentifiedImageError, OSError):
                return self.error(400, "that is not a photo")
            with lock:
                label = predict.segment(model, rgb, device=device, **predict.TTA)
                label = predict.veto(label, predict.segment(context, rgb, device=device), veto_ids, wall_ids)
            rgba = np.zeros(label.shape + (4,), np.uint8)
            rgba[np.isin(label, wall_ids)] = 255
            buf = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buf, "PNG")
            self.reply(200, buf.getvalue(), "image/png")

    return Handler


def main():
    p = argparse.ArgumentParser(description="Serve the editor with automatic wall detection")
    p.add_argument("--run", default=os.path.join(ROOT, "runs", "hand2-ftw8k", "best"), help="checkpoint from training/train.py")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if not os.path.isdir(a.run):
        sys.exit("no checkpoint at %s; train one with training/train.py, or pass --run" % a.run)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = predict.load(a.run, device)
    context, veto_ids = predict.load_context(device)
    wall_ids = [c["id"] for c in classes if c["name"] in WALL]
    server = ThreadingHTTPServer(("127.0.0.1", a.port),
                                 functools.partial(handler(model, context, veto_ids, wall_ids, device), directory=HERE))
    print("model %s on %s\nopen http://localhost:%d   (Ctrl+C to stop)" % (a.run, device, a.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
