"""Tests for intake.py. Standard library only:  py -3 -m unittest dataset/test_intake.py -v"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import ExifTags, Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intake  # noqa: E402

GPS = ExifTags.IFD.GPSInfo


def photo(seed, size=(1200, 900)):
    """Something photo-like: smooth colour structure plus fine noise, different per seed."""
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    a = np.asarray(coarse, np.int16) + rng.integers(-12, 12, (size[1], size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def with_exif(img, path, gps=True, orientation=None, taken="2026:10:01 11:31:00"):
    exif = Image.Exif()
    if orientation:
        exif[ExifTags.Base.Orientation] = orientation
    exif.get_ifd(intake.EXIF_IFD)[intake.DATE_TAKEN] = taken
    if gps:
        g = exif.get_ifd(GPS)
        g[ExifTags.GPS.GPSLatitudeRef] = "N"
        g[ExifTags.GPS.GPSLatitude] = (51.0, 26.0, 30.0)
        g[ExifTags.GPS.GPSLongitudeRef] = "E"
        g[ExifTags.GPS.GPSLongitude] = (5.0, 28.0, 40.0)
    img.save(path, "JPEG", quality=95, exif=exif)


class Intake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, "raw")
        self.out = os.path.join(self.tmp, "images")
        self.manifest = os.path.join(self.tmp, "manifest.json")
        os.makedirs(self.raw)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_intake(self, **kw):
        return intake.run(self.raw, self.out, self.manifest, log=lambda *_: None, **kw)

    def outputs(self):
        return sorted(os.listdir(self.out)) if os.path.isdir(self.out) else []

    def entries(self):
        with open(self.manifest, encoding="utf-8") as f:
            return list(json.load(f)["images"].values())

    def size(self, name):
        with Image.open(os.path.join(self.out, name)) as im:
            return im.size

    def test_gps_and_all_metadata_are_removed(self):
        src = os.path.join(self.raw, "house.jpg")
        with_exif(photo(1), src)
        with Image.open(src) as im:  # the test only means something if the input really has GPS
            self.assertTrue(im.getexif().get_ifd(GPS))

        self.run_intake()
        [name] = self.outputs()
        path = os.path.join(self.out, name)
        with Image.open(path) as im:
            self.assertEqual(len(im.getexif()), 0)
            self.assertNotIn("exif", im.info)
        with open(path, "rb") as f:
            self.assertNotIn(b"Exif", f.read(65536))
        with open(self.manifest, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("51.0", text)
        self.assertNotIn("GPS", text)

    def test_capture_date_is_kept_in_the_manifest(self):
        with_exif(photo(2), os.path.join(self.raw, "a.jpg"), taken="2025:06:14 09:00:00")
        self.run_intake()
        [entry] = self.entries()
        self.assertEqual(entry["taken"], "2025:06:14 09:00:00")

    def test_turned_upright_from_exif_orientation(self):
        # Orientation 6: stored landscape, meant to be viewed rotated a quarter turn.
        with_exif(photo(3, (800, 400)), os.path.join(self.raw, "sideways.jpg"), orientation=6)
        self.run_intake()
        self.assertEqual(self.size(self.outputs()[0]), (400, 800))

    def test_scaled_down_but_never_up(self):
        photo(4, (3000, 2000)).save(os.path.join(self.raw, "big.png"))
        photo(5, (640, 480)).save(os.path.join(self.raw, "small.png"))
        self.run_intake(max_side=2048)
        sizes = sorted(self.size(n) for n in self.outputs())
        self.assertEqual(sizes, [(640, 480), (2048, 1365)])

    def test_exact_copy_is_dropped_and_recorded(self):
        img = photo(6)
        img.save(os.path.join(self.raw, "one.png"))
        img.save(os.path.join(self.raw, "copy of one.png"))
        report = self.run_intake()
        self.assertEqual(len(self.outputs()), 1)
        self.assertEqual(len(report["exact"]), 1)
        [entry] = self.entries()
        self.assertEqual(len(entry["duplicates"]), 1)

    def test_near_copy_is_dropped_unless_asked_to_keep(self):
        img = photo(7)
        img.save(os.path.join(self.raw, "original.png"))
        # The same photo as a messenger app would send it: smaller and recompressed.
        img.resize((600, 450), Image.LANCZOS).save(os.path.join(self.raw, "whatsapp.jpg"), quality=60)
        report = self.run_intake()
        self.assertEqual(len(self.outputs()), 1)
        self.assertEqual(len(report["near"]), 1)

        shutil.rmtree(self.out)
        os.remove(self.manifest)
        self.run_intake(keep_near=True)
        self.assertEqual(len(self.outputs()), 2)

    def test_different_photos_are_all_kept(self):
        for i in range(5):
            photo(100 + i).save(os.path.join(self.raw, "p%d.png" % i))
        report = self.run_intake()
        self.assertEqual(len(self.outputs()), 5)
        self.assertEqual(report["near"], [])

    def test_running_twice_adds_nothing_the_second_time(self):
        photo(8).save(os.path.join(self.raw, "a.png"))
        photo(9).save(os.path.join(self.raw, "b.png"))
        self.run_intake()
        second = self.run_intake()
        self.assertEqual(len(self.outputs()), 2)
        self.assertEqual(second["added"], [])
        self.assertEqual(second["exact"], [])

    def test_unreadable_file_is_reported_not_fatal(self):
        with open(os.path.join(self.raw, "broken.jpg"), "wb") as f:
            f.write(b"not really a jpeg")
        photo(10).save(os.path.join(self.raw, "fine.png"))
        report = self.run_intake()
        self.assertEqual(len(self.outputs()), 1)
        self.assertEqual(report["skipped"][0][0], "broken.jpg")

    def test_dry_run_writes_nothing(self):
        photo(11).save(os.path.join(self.raw, "a.png"))
        report = self.run_intake(dry_run=True)
        self.assertEqual(len(report["added"]), 1)
        self.assertFalse(os.path.exists(self.out))
        self.assertFalse(os.path.exists(self.manifest))


if __name__ == "__main__":
    unittest.main()
