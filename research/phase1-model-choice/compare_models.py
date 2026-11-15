"""Phase 1: which pre-trained segmentation model should Phase 3 fine-tune?

SAM 2 is settled as the labelling assistant (research/phase1-segmentation). That
leaves the plan's other two candidates for the product model: SegFormer and
Mask2Former. This compares them on the three things that decide it here:

  1. Does it fit?  Fine-tuning has to run on this laptop's 4 GB RTX 3050. The peak
     memory of one training step (forward, backward, optimiser) is measured for
     each model, in a fresh process so the numbers do not leak into each other.
  2. How good are its features for OUR surfaces?  Each model's ADE20K-trained
     classes are mapped onto ours (wall, building, house -> walls; floor, road,
     sidewalk, path -> ground; window, door, plant, tree, flower -> openings) and
     scored zero-shot against the same hand-marked masks the SAM 2 benchmark used.
     The opening score matters most: telling a window from a wall is exactly
     what SAM 2 could not do.
  3. How fast is it?  Seconds per photo on the CPU, which is what M4 runs on today.

Zero-shot scores are a proxy for how much fine-tuning has to fix, not a forecast
of the fine-tuned result. Memory is measured on the CPU in fp32, because the
installed PyTorch has no CUDA; on the GPU, mixed precision brings activations
down and the CUDA context adds roughly 0.5 GB.

Run:  .venv\\Scripts\\python research/phase1-model-choice/compare_models.py
Out:  results.json, results.md, results/<house>.jpg
"""
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "research", "phase1-segmentation"))
sys.path.insert(0, os.path.join(ROOT, "poc", "tools"))

import benchmark_sam as bm  # noqa: E402  (same ground truth and IoU as the SAM 2 benchmark)
import build_showcase as bs  # noqa: E402

OUT = os.path.join(HERE, "results")

MODELS = [
    ("SegFormer-B0", "nvidia/segformer-b0-finetuned-ade-512-512"),
    ("SegFormer-B1", "nvidia/segformer-b1-finetuned-ade-512-512"),
    ("SegFormer-B2", "nvidia/segformer-b2-finetuned-ade-512-512"),
    ("Mask2Former Swin-T", "facebook/mask2former-swin-tiny-ade-semantic"),
]
GROUPS = {
    "wall": ["wall", "building", "house"],
    "ground": ["floor", "road", "sidewalk", "path"],
    "opening": ["windowpane", "door", "screen door", "plant", "tree", "flower"],
}
OUR_CLASSES = 8          # dataset/classes.json: background plus seven surface classes
CROP, BATCH = 512, 2     # the training crop and batch the pipeline will use


# ------------------------------------------------------------------ memory
def memory_mb():
    """(current, peak) resident memory of this process in MB."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as wt

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        # Without these, the 64-bit process handle is passed as a 32-bit int and the call fails silently.
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return peak, peak


def load_for_training(repo):
    import transformers as tf
    labels = {i: "c%d" % i for i in range(OUR_CLASSES)}
    cls = tf.Mask2FormerForUniversalSegmentation if "mask2former" in repo else tf.SegformerForSemanticSegmentation
    return cls.from_pretrained(repo, num_labels=OUR_CLASSES, id2label=labels,
                               label2id={v: k for k, v in labels.items()}, ignore_mismatched_sizes=True)


def training_batch(repo):
    """A random batch shaped like a real one: blocky label maps over our class set."""
    import torch
    g = torch.Generator().manual_seed(0)
    pixels = torch.randn(BATCH, 3, CROP, CROP, generator=g)
    coarse = torch.randint(0, OUR_CLASSES, (BATCH, 1, 8, 8), generator=g).float()
    labels = torch.nn.functional.interpolate(coarse, size=(CROP, CROP), mode="nearest")[:, 0].long()
    if "mask2former" not in repo:
        return {"pixel_values": pixels, "labels": labels}
    masks, classes = [], []
    for lab in labels:
        present = lab.unique()
        masks.append(torch.stack([(lab == c).float() for c in present]))
        classes.append(present)
    return {"pixel_values": pixels, "mask_labels": masks, "class_labels": classes}


def measure_memory(repo):
    """Run in a fresh process: peak memory of two training steps above what the model itself holds."""
    import torch
    model = load_for_training(repo).train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5)
    batch = training_batch(repo)
    params = sum(p.numel() for p in model.parameters())
    before, peak_before = memory_mb()
    t = time.time()
    for _ in range(2):  # the second step is the steady state: the optimiser's buffers exist by then
        opt.zero_grad()
        model(**batch).loss.backward()
        opt.step()
    secs = (time.time() - t) / 2
    _, peak = memory_mb()
    print(json.dumps({"params_m": round(params / 1e6, 1), "model_mb": round(before),
                      "step_peak_mb": round(peak - before) if peak > peak_before else None,
                      "total_peak_mb": round(peak), "cpu_step_s": round(secs, 1)}))


# --------------------------------------------------------------- inference
def load_for_inference(repo):
    import transformers as tf
    proc = tf.AutoImageProcessor.from_pretrained(repo)
    cls = tf.Mask2FormerForUniversalSegmentation if "mask2former" in repo else tf.SegformerForSemanticSegmentation
    model = cls.from_pretrained(repo).eval()
    names = {i: n for i, n in model.config.id2label.items()}
    ids = {k: [i for i, n in names.items() if n.split(",")[0].strip() in v] for k, v in GROUPS.items()}

    def segment(rgb):
        import torch
        with torch.inference_mode():
            inputs = proc(images=rgb, return_tensors="pt")
            out = model(**inputs)
            seg = proc.post_process_semantic_segmentation(out, target_sizes=[rgb.shape[:2]])[0]
        return seg.numpy()

    return segment, ids


def openings_of(img, surface):
    """The hand-marked cut-outs: windows, doors, pipes, ivy, inside the surface outline."""
    h, w = img.shape[:2]
    area, cut = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for part in surface["parts"]:
        bs.fill(area, part["poly"])
        for poly in part.get("erase", []):
            bs.fill(cut, poly)
    return ((area > 127) & (cut > 127)).astype(np.uint8)


def coloured(img, seg, ids):
    v = img.copy()
    for group, colour in (("wall", (47, 102, 232)), ("ground", (77, 163, 63)), ("opening", (240, 240, 240))):
        m = np.isin(seg, ids[group])
        v[m] = (v[m] * 0.45 + np.array(colour) * 0.55).astype(np.uint8)
    return v


def label(v, text):
    v = v.copy()
    cv2.rectangle(v, (0, 0), (v.shape[1] - 1, 26), (0, 0, 0), -1)
    cv2.putText(v, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return v


def houses():
    for house in bs.HOUSES:
        img = cv2.imread(os.path.join(bs.SRC, house["file"]), cv2.IMREAD_COLOR)
        if house.get("crop"):
            x0, y0, x1, y1 = house["crop"]
            img = img[y0:y1, x0:x1].copy()
        yield house, img


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, summary = [], []
    panels = {h["id"]: [] for h in bs.HOUSES}
    for house, img in houses():
        gt = np.zeros(img.shape[:2], np.uint8)
        for s in house["surfaces"]:
            gt = np.maximum(gt, bm.outline_only(img, s) * (2 if s["kind"] == "ground" else 1))
        v = img.copy()
        for val, colour in ((1, (47, 102, 232)), (2, (77, 163, 63))):
            m = gt == val
            v[m] = (v[m] * 0.45 + np.array(colour) * 0.55).astype(np.uint8)
        panels[house["id"]].append(label(v, house["title"] + ": hand-marked"))

    for name, repo in MODELS:
        print("\n" + name + " (" + repo + ")", flush=True)
        r = subprocess.run([sys.executable, __file__, "--memory", repo], capture_output=True, text=True)
        try:
            mem = json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            mem = {"error": (r.stderr or r.stdout).strip().splitlines()[-1:]}
        print("  memory:", mem, flush=True)

        segment, ids = load_for_inference(repo)
        times, walls, grounds, opens = [], [], [], []
        for house, img in houses():
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = time.time()
            seg = segment(rgb)
            times.append(time.time() - t)
            for s in house["surfaces"]:
                geo = bm.outline_only(img, s)
                pred = np.isin(seg, ids[s["kind"] if s["kind"] == "ground" else "wall"]).astype(np.uint8)
                score = bm.iou(pred, geo)
                row = dict(model=name, house=house["title"], surface=s["name"], iou=round(score, 3))
                if s["kind"] == "wall":
                    cut = openings_of(img, s)
                    found = np.isin(seg, ids["opening"]) & (cut > 0)
                    row["openings_found"] = round(found.sum() / max(1, cut.sum()), 3)
                    opens.append(row["openings_found"])
                    walls.append(score)
                else:
                    grounds.append(score)
                rows.append(row)
                print("  %-12s %-12s IoU %.3f%s" % (house["id"], s["name"], score,
                      "  openings found %.0f%%" % (100 * row["openings_found"]) if "openings_found" in row else ""), flush=True)
            panels[house["id"]].append(label(coloured(img, seg, ids), name))
        summary.append(dict(model=name, repo=repo, wall_iou=round(float(np.mean(walls)), 3),
                            ground_iou=round(float(np.mean(grounds)), 3),
                            openings_found=round(float(np.mean(opens)), 3),
                            cpu_s_per_photo=round(float(np.mean(times[1:] or times)), 2), **mem))

    for hid, ps in panels.items():
        h = max(p.shape[0] for p in ps)
        strip = np.hstack([cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 4, cv2.BORDER_CONSTANT) for p in ps])
        if strip.shape[1] > 3000:
            s = 3000 / strip.shape[1]
            strip = cv2.resize(strip, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, hid + ".jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 86])

    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    lines = ["| Model | Params | Wall IoU | Ground IoU | Openings found | CPU s / photo | Training step peak | CPU s / step |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        peak = "%.1f GB" % (s["step_peak_mb"] / 1024) if s.get("step_peak_mb") else "n/a"
        lines.append("| %s | %sM | %.3f | %.3f | %.0f%% | %.2f | %s | %s |" % (
            s["model"], s.get("params_m", "?"), s["wall_iou"], s["ground_iou"], 100 * s["openings_found"],
            s["cpu_s_per_photo"], peak, s.get("cpu_step_s", "?")))
    lines += ["", "| Model | House | Surface | IoU | Openings found |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %.3f | %s |" % (r["model"], r["house"], r["surface"], r["iou"],
                     "%.0f%%" % (100 * r["openings_found"]) if "openings_found" in r else ""))
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:2 + len(summary)]))


if __name__ == "__main__":
    if "--memory" in sys.argv:
        measure_memory(sys.argv[sys.argv.index("--memory") + 1])
    else:
        main()
