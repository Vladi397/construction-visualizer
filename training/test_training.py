"""End-to-end check of the training pipeline on the four-house practice set.

    .venv\\Scripts\\python -m unittest training/test_training.py -v

Trains the smallest SegFormer for a few dozen steps on the CPU (about a minute)
and checks that everything a real run depends on actually happens: the loss
falls, per-class IoU is written, a checkpoint is saved, and that checkpoint
segments a photo into valid class ids. It does not judge model quality; four
photos cannot.
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import make_fixture  # noqa: E402
import predict  # noqa: E402
import pseudo_label  # noqa: E402
import train  # noqa: E402


class Split(unittest.TestCase):
    def test_split_is_stable_as_photos_are_added(self):
        pairs = [("img_%03d" % i, "", "") for i in range(200)]
        _, val_before = data.split(pairs[:100])
        _, val_after = data.split(pairs)
        kept = {k for k, _, _ in val_after if int(k[4:]) < 100}
        self.assertEqual(kept, {k for k, _, _ in val_before})

    def test_tiny_sets_still_get_both_sides(self):
        for n in (2, 3, 4):
            tr, va = data.split([("p%d" % i, "", "") for i in range(n)])
            self.assertTrue(tr and va, n)
            self.assertEqual(len(tr) + len(va), n)


class Veto(unittest.TestCase):
    def test_only_wall_pixels_the_context_rejects_change(self):
        label = np.array([[1, 1, 7, 0], [2, 1, 1, 3]], np.uint8)     # facade, plinth, opening, path
        context = np.array([[2, 9, 2, 2], [2, 2, 5, 2]], np.uint8)   # 2 = sky in this toy context
        out = predict.veto(label, context, veto_ids=[2], wall_ids=[1, 2])
        np.testing.assert_array_equal(out, [[0, 1, 7, 0], [0, 0, 1, 3]])
        np.testing.assert_array_equal(label, [[1, 1, 7, 0], [2, 1, 1, 3]])  # input left alone


class PseudoLabel(unittest.TestCase):
    def test_roof_and_veto_become_background_and_unsure_is_ignored(self):
        label = np.array([[1, 1, 1, 7]], np.uint8)          # facade x3, opening
        scene = np.array([[2, 9, 9, 9]], np.uint8)          # 2 = sky in this toy context
        roof = np.array([[False, True, False, True]])
        sure = np.array([[True, True, False, True]])
        out = pseudo_label.combine(label, sure, scene, roof, veto_ids=[2], wall_ids=[1, 2])
        np.testing.assert_array_equal(out, [[0, 0, 255, 7]])  # an opening on a roof stays an opening


class ClassWeights(unittest.TestCase):
    def test_named_classes_get_their_weight_and_the_rest_one(self):
        classes = [{"id": 0, "name": "background"}, {"id": 1, "name": "facade"}, {"id": 2, "name": "path"}]
        self.assertIsNone(train.class_weights([], classes, "cpu"))
        self.assertEqual(train.class_weights(["path=3"], classes, "cpu").tolist(), [1.0, 1.0, 3.0])
        with self.assertRaises(SystemExit):
            train.class_weights(["roof=2"], classes, "cpu")


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.data = make_fixture.build(os.path.join(cls.tmp, "fixture"))
        cls.out = train.main(["--data", cls.data, "--runs", os.path.join(cls.tmp, "runs"), "--name", "smoke",
                              "--model", "nvidia/segformer-b0-finetuned-ade-512-512",
                              "--iters", "60", "--eval-every", "30", "--crop", "256", "--long-side", "512",
                              "--batch", "2", "--lr", "2e-4"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_loss_falls(self):
        with open(os.path.join(self.out, "log.csv"), encoding="utf-8") as f:
            losses = [float(r["loss"]) for r in csv.DictReader(f)]
        self.assertEqual(len(losses), 60)
        self.assertLess(np.mean(losses[-15:]), np.mean(losses[:15]) * 0.8)

    def test_per_class_iou_is_recorded(self):
        with open(os.path.join(self.out, "metrics.json"), encoding="utf-8") as f:
            history = json.load(f)
        self.assertEqual([h["iter"] for h in history], [30, 60])
        per = history[-1]["per_class"]
        self.assertEqual(set(per), {"background", "facade", "plinth", "path", "step", "floor", "interior_wall", "exclusion"})
        self.assertIsNone(per["floor"])           # no interior floor in the fixture, so no score
        self.assertIsNotNone(per["background"])

    def test_split_is_recorded_and_disjoint(self):
        with open(os.path.join(self.out, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertTrue(cfg["train"] and cfg["val"])
        self.assertFalse(set(cfg["train"]) & set(cfg["val"]))

    def test_checkpoint_segments_a_photo(self):
        model, classes = predict.load(os.path.join(self.out, "best"))
        rgb = Image.open(os.path.join(self.data, "images", "fixture_cottage.jpg")).convert("RGB")
        label = predict.segment(model, rgb, long_side=512)
        self.assertEqual(label.shape, (rgb.height, rgb.width))
        self.assertTrue(set(np.unique(label).tolist()) <= {c["id"] for c in classes})
        tta = predict.segment(model, rgb, long_side=512, **predict.TTA)  # several sizes + mirror, as the app runs it
        self.assertEqual(tta.shape, label.shape)
        self.assertTrue(set(np.unique(tta).tolist()) <= {c["id"] for c in classes})


if __name__ == "__main__":
    unittest.main()
