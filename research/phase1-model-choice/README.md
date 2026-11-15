# Decision record: which model to fine-tune

**Phase 1, the last half of the segmentation decision.** Run on 15 November
2026. Closes the plan's open question "segmentation architecture and training
framework".

## The question

The plan shortlists SAM 2, SegFormer and Mask2Former. The first benchmark
(`research/phase1-segmentation/`) gave SAM 2 the labelling job, because it
returns a visually coherent region rather than a semantic surface. That leaves
SegFormer and Mask2Former for the product model, the one Phase 3 fine-tunes on
the labelled photos.

Three things decide it here, in this order:

1. **It has to fit.** Fine-tuning runs on this laptop's RTX 3050, which has 4 GB.
2. **Its features have to suit our surfaces**, above all telling a window from
   the wall around it, which is what SAM 2 could not do.
3. **It should be quick**, because Phase 3 budgets 11 hours for training runs and
   every run that finishes sooner is another iteration.

## Method

Four checkpoints, each pre-trained on ADE20K, the standard scene-parsing set:
SegFormer B0, B1 and B2, and Mask2Former with a Swin-Tiny backbone.

**Quality, zero-shot.** ADE20K's classes are mapped onto ours: wall, building
and house count as walls; floor, road, sidewalk and path as ground; window,
door, plant, tree and flower as openings. Each model is scored against the
same hand-marked masks as the SAM 2 benchmark, on the same four showcase
houses, with the same IoU code (`benchmark_sam.py` is imported, not copied).
*Openings found* is the share of the hand-erased windows, doors, pipes and
plants that the model labels as an opening.

**Memory.** Two full training steps (forward, backward, AdamW) at the crop and
batch Phase 3 will use, 512 × 512 and a batch of 2, with the head resized to
our 8 classes. Each model runs in its own process, and the figure is the peak
memory of the steps above what the loaded model already held.

Reproduce with `.venv\Scripts\python research/phase1-model-choice/compare_models.py`.
Raw numbers in `results.json` and `results.md`; images in `results/`.

## Results

| Model | Params | Wall IoU | Ground IoU | Openings found | Training step | CPU per photo |
|---|---|---|---|---|---|---|
| SegFormer-B0 | 3.7 M | 0.370 | 0.875 | 6% | 1.0 GB | 1.0 s |
| **SegFormer-B1** | 13.7 M | 0.371 | 0.840 | 6% | **1.3 GB** | 1.3 s |
| SegFormer-B2 | 27.4 M | 0.378 | 0.854 | 6% | 2.8 GB | 2.6 s |
| Mask2Former Swin-T | 47.4 M | 0.379 | 0.849 | 6% | **4.0 GB** | 2.1 s |

One training step on the CPU takes 1.8 s for B0, 3.0 s for B1, 9.2 s for B2
and 13.7 s for Mask2Former.

## What the numbers mean

**Zero-shot, the four are the same model.** Wall IoU spans 0.370 to 0.379 and
every one of them finds 6% of the openings. Thirteen times the parameters buys
nothing on our surfaces. So quality cannot separate them, and the decision
falls to fit and speed.

**None of them can see an opening.** `results/gothic.jpg` shows why: every
model labels the whole rectory as building, roof included, with every window
inside it. Only the ivy comes out as plant. ADE20K annotates distant buildings
as one region, and that is what these models learned. This is the SAM 2
finding again, now on a second family of models: the opening has to be taught,
which is exactly what fine-tuning on our own labels is for.

**Ground is nearly free for all of them**, at 0.84 to 0.88 with no training.
Paths and driveways will be the easy classes, as they were for SAM 2.

**Mask2Former does not fit.** Its training step alone needs 4.0 GB, before the
model's own weights and before the half gigabyte the CUDA context takes on a
GPU. On a 4 GB card that does not run at a batch of 2. Mixed precision would cut
the activations, but it would still be the tightest fit for the least gain, and
its loss needs Hungarian matching, which adds `scipy` and is the slowest step
here by far.

## Decision

1. **SegFormer, not Mask2Former.** Equal quality, a third of the memory, and a
   plain per-pixel loss.
2. **B1 is the default.** It trains in 1.3 GB, which leaves room on a 4 GB card
   for a larger batch or bigger crops, and its steps are three times quicker
   than B2's, so more iterations fit in Phase 3's 11 hours.
3. **B2 is the one upgrade to try**, if B1's per-class IoU falls short after
   fine-tuning. At 2.8 GB it should fit with mixed precision, but that has to
   be confirmed on the GPU first. The training pipeline takes the checkpoint as
   a flag, so the switch costs a re-run, not a rewrite.

## Limitations

- **Memory was measured on the CPU in fp32**, because the PyTorch installed in
  the project has no CUDA. GPU memory under mixed precision will be lower,
  plus about 0.5 GB of CUDA context. The ranking will hold; the absolute GPU
  numbers need confirming once CUDA PyTorch is installed.
- **Zero-shot is a proxy.** It shows how much fine-tuning has to fix, not what
  the fine-tuned result will be. With the four models this close, it says
  little about which one fine-tunes best.
- **Four houses, six surfaces**, as in the SAM 2 benchmark. Enough to see that
  the models do not differ, not enough to rank close ones.
- **Mask2Former loaded with two weights missing** (the backbone's final layer
  norm), which transformers reported. Its scores track SegFormer's closely, so
  this does not look like it changed the result, but its quality numbers carry
  that caveat.
- **`scipy` was added to the virtual environment** to run Mask2Former at all.
  The chosen model does not need it.
