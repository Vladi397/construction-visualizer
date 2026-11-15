"""Phase 2 photo intake: raw photos in, a clean, private, de-duplicated set out.

    py -3 dataset/intake.py                                   # dataset/raw -> dataset/images
    py -3 dataset/intake.py D:/photos/archive --source archive
    py -3 dataset/intake.py --dry-run                         # report only, write nothing

What happens to every photo, in order:

  1. It is turned upright using its EXIF orientation, so a label drawn on it lines
     up with what you see.
  2. Duplicates are dropped: exact copies by a hash of the pixels, and near copies
     (the same photo resized, recompressed, or sent through WhatsApp) by a 64-bit
     difference hash. Near copies are reported, so a false match can be kept with
     --keep-near-duplicates.
  3. It is scaled down to --max-side on its long side. Never up.
  4. It is saved as a JPEG with no metadata at all. Phone photos carry the GPS
     position of the customer's house, and none of it leaves this script.

Output names come from the pixels (img_<12 hex>.jpg), so running the script
twice over the same folder adds nothing the second time. manifest.json records
where each image came from; it is git-ignored along with the photos themselves.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"}
NEAR = 4          # max differing bits of 64 for two photos to count as the same photo
EXIF_IFD, DATE_TAKEN = 0x8769, 36867

try:  # iPhones save HEIC by default; Pillow reads it only with this plugin installed
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False


def dhash(img):
    """64-bit difference hash: is each pixel brighter than its right neighbour, on a 9x8 thumbnail."""
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def date_taken(img):
    try:
        v = img.getexif().get_ifd(EXIF_IFD).get(DATE_TAKEN)
        return (str(v).strip() or None) if v else None
    except Exception:  # noqa: BLE001  (broken EXIF is common and never fatal)
        return None


def load_manifest(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"images": {}}


def photos_in(src):
    for root, _, files in os.walk(src):
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in PHOTO_EXT:
                yield os.path.join(root, name)


def run(src, out, manifest_path, max_side=2048, source="", keep_near=False, dry_run=False, log=print):
    manifest = load_manifest(manifest_path)
    images = manifest["images"]
    hashes = [(k, int(v["dhash"], 16)) for k, v in images.items()]
    report = {"added": [], "exact": [], "near": [], "skipped": []}
    if not dry_run:
        os.makedirs(out, exist_ok=True)

    for path in sorted(photos_in(src)):
        rel = os.path.relpath(path, src)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".heic", ".heif") and not HEIC:
            report["skipped"].append((rel, "HEIC needs: py -3 -m pip install pillow-heif"))
            continue
        try:
            with Image.open(path) as raw:
                taken = date_taken(raw)
                img = ImageOps.exif_transpose(raw).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            report["skipped"].append((rel, "unreadable: " + type(e).__name__))
            continue

        sha = hashlib.sha256(img.tobytes()).hexdigest()
        key = sha[:12]
        if key in images:
            entry = images[key]
            if rel != entry["original"] and rel not in entry.setdefault("duplicates", []):
                entry["duplicates"].append(rel)
                report["exact"].append((rel, key))
            continue

        dh = dhash(img)
        twin = next((k for k, h in hashes if bin(h ^ dh).count("1") <= NEAR), None)
        if twin and not keep_near:
            dupes = images[twin].setdefault("duplicates", [])
            if rel not in dupes:
                dupes.append(rel)
            report["near"].append((rel, twin))
            continue

        w, h = img.size
        if max(w, h) > max_side:
            s = max_side / max(w, h)
            img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
        # A fresh image carries no info dict, so nothing from the original file can be written back.
        clean = Image.frombytes("RGB", img.size, img.tobytes())
        name = "img_%s.jpg" % key
        if not dry_run:
            clean.save(os.path.join(out, name), "JPEG", quality=92, optimize=True)
        images[key] = {"file": name, "source": source, "original": rel, "taken": taken,
                       "original_size": [w, h], "size": list(clean.size), "dhash": "%016x" % dh,
                       "added": datetime.date.today().isoformat()}
        hashes.append((key, dh))
        report["added"].append((rel, key))

    if not dry_run:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)

    log("added %d, exact copies %d, near copies %d, skipped %d   (%d images in total)"
        % (len(report["added"]), len(report["exact"]), len(report["near"]), len(report["skipped"]), len(images)))
    for rel, key in report["near"]:
        log("  near copy  %s  ~ %s" % (rel, images[key]["original"]))
    for rel, why in report["skipped"]:
        log("  skipped    %s  (%s)" % (rel, why))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", nargs="?", default=os.path.join(HERE, "raw"), help="folder of photos, searched recursively")
    p.add_argument("--out", default=os.path.join(HERE, "images"))
    p.add_argument("--manifest", default=os.path.join(HERE, "manifest.json"))
    p.add_argument("--max-side", type=int, default=2048)
    p.add_argument("--source", default="", help="where the photos came from, e.g. archive or own")
    p.add_argument("--keep-near-duplicates", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not os.path.isdir(a.src):
        sys.exit("no such folder: " + a.src)
    run(a.src, a.out, a.manifest, a.max_side, a.source, a.keep_near_duplicates, a.dry_run)


if __name__ == "__main__":
    main()
