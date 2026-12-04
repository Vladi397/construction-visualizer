"""Phase 3: fine-tune SegFormer on the labelled photos and report per-class IoU.

    .venv\\Scripts\\python training/train.py --name first-run
    .venv\\Scripts\\python training/train.py --name b2-try --model nvidia/segformer-b2-finetuned-ade-512-512

Trains on every photo the labelling tool marked done in dataset/, holds a fixed
share of them out for validation (see data.split), and writes to runs/<name>/:

    log.csv        loss and learning rate as training goes
    metrics.json   per-class IoU at every evaluation
    best/          the checkpoint with the best mean IoU so far, ready for predict.py
    last/          the checkpoint at the end

The model and its defaults follow research/phase1-model-choice: SegFormer-B1,
512 px crops, a batch of 2. On a GPU it trains in mixed precision; on the CPU it
still runs, just slowly, which is enough to check the pipeline.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import data  # noqa: E402

DEFAULT_MODEL = "nvidia/segformer-b1-finetuned-ade-512-512"


def build_model(base, classes, ignore):
    from transformers import SegformerForSemanticSegmentation
    id2label = {c["id"]: c["name"] for c in classes}
    model = SegformerForSemanticSegmentation.from_pretrained(
        base, num_labels=len(classes), id2label=id2label, label2id={v: k for k, v in id2label.items()},
        ignore_mismatched_sizes=True)  # the head is new: 150 ADE20K classes become our 8
    model.config.semantic_loss_ignore_index = ignore
    return model


def confusion(pred, gt, n, ignore):
    keep = gt != ignore
    return np.bincount(gt[keep] * n + pred[keep], minlength=n * n).reshape(n, n)


def scores(conf, classes):
    """Per-class IoU from a confusion matrix, rows = truth. Classes absent from the truth get none."""
    tp = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - tp
    present = conf.sum(1) > 0
    per = {c["name"]: (round(float(tp[c["id"]] / union[c["id"]]), 4) if present[c["id"]] else None) for c in classes}
    vals = [v for v in per.values() if v is not None]
    return per, round(float(np.mean(vals)), 4) if vals else 0.0


@torch.inference_mode()
def logits_at(model, pixels, size):
    out = model(pixel_values=pixels).logits
    return torch.nn.functional.interpolate(out, size=size, mode="bilinear", align_corners=False)


def evaluate(model, loader, classes, ignore, device, amp):
    model.eval()
    n = len(classes)
    conf = np.zeros((n, n), np.int64)
    for _, pixels, label in loader:
        with torch.autocast(device.type, enabled=amp):
            lg = logits_at(model, pixels.to(device), label.shape[-2:])
        conf += confusion(lg.argmax(1).cpu().numpy().ravel(), label.numpy().ravel(), n, ignore)
    model.train()
    return scores(conf, classes)


def lr_at(it, total, base, warmup):
    if it < warmup:
        return base * (it + 1) / warmup
    return base * (1 - (it - warmup) / max(1, total - warmup)) ** 1.0


def class_weights(pairs, classes, device):
    """["path=3", "step=3"] -> a weight per class id, 1 for the rest; None when no weights are given."""
    if not pairs:
        return None
    ids = {c["name"]: c["id"] for c in classes}
    w = torch.ones(len(classes))
    for pair in pairs:
        name, _, value = pair.partition("=")
        if name not in ids:
            sys.exit("--class-weight: no class called %r; the classes are %s" % (name, ", ".join(ids)))
        w[ids[name]] = float(value)
    return w.to(device)


def save(model, classes_path, path):
    model.save_pretrained(path)
    shutil.copyfile(classes_path, os.path.join(path, "classes.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Fine-tune SegFormer on the labelled photos")
    p.add_argument("--data", nargs="+", default=[os.path.join(ROOT, "dataset")],
                   help="one or more labelled folders, trained on together; the first one's classes.json is used")
    p.add_argument("--name", default=time.strftime("%Y%m%d-%H%M"))
    p.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--long-side", type=int, default=1024, help="photos are worked on at this size before cropping")
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--include-unfinished", action="store_true", help="also train on photos not marked done")
    p.add_argument("--test", help="a second labelled folder to score the best checkpoint on at the end, "
                                  "e.g. runs/fixture: photos from another source than the training set")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class-weight", nargs="*", default=[], metavar="NAME=W",
                   help="weigh a class's pixels in the loss, e.g. path=3 step=3, so rare classes are not drowned out")
    a = p.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if a.device == "auto" else a.device))
    amp = device.type == "cuda"

    classes, ignore = data.load_classes(a.data[0])
    pairs = [p for d in a.data for p in data.labelled(d, a.include_unfinished)]
    if len(pairs) < 2:
        sys.exit("need at least 2 photos marked done in %s, found %d" % (" + ".join(a.data), len(pairs)))
    train, val = data.split(pairs, a.val_fraction)
    out = os.path.join(a.runs, a.name)
    os.makedirs(out, exist_ok=True)
    print("%d photos: %d train, %d validation · %s on %s%s" % (
        len(pairs), len(train), len(val), a.model, device, " (mixed precision)" if amp else ""), flush=True)

    weight = class_weights(a.class_weight, classes, device)
    model = build_model(a.model, classes, ignore).to(device).train()
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    # The new head starts from nothing, the encoder from good features: the head learns ten times faster.
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=amp)

    loader = torch.utils.data.DataLoader(data.Train(train, a.crop, ignore=ignore, long_side=a.long_side),
                                         batch_size=a.batch, shuffle=True, drop_last=len(train) >= a.batch,
                                         num_workers=a.workers)
    val_loader = torch.utils.data.DataLoader(data.Val(val, a.long_side), batch_size=1)
    classes_path = os.path.join(a.data[0], "classes.json")
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(vars(a), train=[k for k, _, _ in train], val=[k for k, _, _ in val]), f, indent=1)

    log = open(os.path.join(out, "log.csv"), "w", newline="", encoding="utf-8")
    w = csv.writer(log)
    w.writerow(["iter", "loss", "lr", "seconds"])
    history, best, t0, it = [], -1.0, time.time(), 0
    warmup = max(1, a.iters // 20)
    batches = iter(loader)
    while it < a.iters:
        try:
            pixels, labels = next(batches)
        except StopIteration:
            batches = iter(loader)
            continue
        for g, mult in zip(opt.param_groups, (1, 10)):
            g["lr"] = lr_at(it, a.iters, a.lr, warmup) * mult
        with torch.autocast(device.type, enabled=amp):
            if weight is None:
                loss = model(pixel_values=pixels.to(device), labels=labels.to(device)).loss
            else:  # the same loss SegFormer computes, with per-class weights
                labels = labels.to(device)
                logits = torch.nn.functional.interpolate(model(pixel_values=pixels.to(device)).logits,
                                                         size=labels.shape[-2:], mode="bilinear", align_corners=False)
                loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weight, ignore_index=ignore)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        it += 1
        if not math.isfinite(loss.item()):
            sys.exit("loss became %s at iteration %d; lower --lr" % (loss.item(), it))
        w.writerow([it, round(loss.item(), 5), "%.2e" % opt.param_groups[0]["lr"], round(time.time() - t0, 1)])
        if it % 20 == 0 or it == a.iters:
            log.flush()
            print("  iter %5d  loss %.4f" % (it, loss.item()), flush=True)

        if it % a.eval_every == 0 or it == a.iters:
            per, miou = evaluate(model, val_loader, classes, ignore, device, amp)
            history.append({"iter": it, "mean_iou": miou, "per_class": per})
            with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=1)
            shown = "  ".join("%s %.2f" % (k, v) for k, v in per.items() if v is not None)
            print("  eval  %5d  mean IoU %.3f  |  %s" % (it, miou, shown), flush=True)
            if miou > best:
                best = miou
                save(model, classes_path, os.path.join(out, "best"))

    log.close()
    save(model, classes_path, os.path.join(out, "last"))
    print("done in %.0f s. best mean IoU %.3f -> %s" % (time.time() - t0, best, os.path.join(out, "best")))

    if a.test:
        from transformers import SegformerForSemanticSegmentation
        chosen = SegformerForSemanticSegmentation.from_pretrained(os.path.join(out, "best")).to(device)
        test = data.labelled(a.test)
        per, miou = evaluate(chosen, torch.utils.data.DataLoader(data.Val(test, a.long_side), batch_size=1),
                             classes, ignore, device, amp)
        with open(os.path.join(out, "test.json"), "w", encoding="utf-8") as f:
            json.dump({"folder": a.test, "photos": [k for k, _, _ in test], "mean_iou": miou, "per_class": per}, f, indent=1)
        print("test on %d photos from %s: mean IoU %.3f  |  %s" % (len(test), a.test, miou, "  ".join(
            "%s %.2f" % (k, v) for k, v in per.items() if v is not None)))
    return out


if __name__ == "__main__":
    main()
