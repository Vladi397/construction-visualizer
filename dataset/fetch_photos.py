"""Openly licensed house photos, for trying the before/after app.

    py -3 dataset/fetch_photos.py 40                          # -> dataset/demo/*.jpg and credits.json
    py -3 dataset/fetch_photos.py 500 dataset/web/images web  # -> photos for training/pseudo_label.py

The demo photos are "before" photos: houses as they stand, to put a stone on,
never trained on. A second folder collects more houses for training; it skips
every demo photo, so the demo stays a fair test. They come through Openverse, the open search
engine for Creative Commons media, from Flickr. Only licences that allow
commercial reuse are kept (CC BY, CC BY-SA, CC0, public domain), since the app
is for a business, and credits.json records the author, licence and source page
of each photo, which those licences require when one is shown. Like customer
photos, they are saved without metadata.

(Wikimedia Commons was tried first; it throttles downloads from a single machine
to the point of being unusable.)
"""
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demo")
API = "https://api.openverse.org/v1/images/"
UA = "StoneVisualizer-student-project/0.1 (Fontys ICT; a few dozen openly licensed house photos)"
QUERIES = ["house facade", "detached house", "plastered house", "suburban house", "house exterior", "cottage house",
           "brick house", "bungalow", "farmhouse", "terraced house", "townhouse", "family home", "house roof",
           "rendered house", "stucco house", "semi-detached house", "country house", "villa house", "dutch house",
           "residential street house"]
COMMERCIAL_OK = {"by", "by-sa", "cc0", "pdm"}


def get(url):
    for attempt in range(4):  # Openverse answers with the odd 429 or 50x; wait and try again
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))


def candidates(query, page):
    # "modification" is the filter Openverse answers reliably; non-commercial licences are dropped below.
    q = urllib.parse.urlencode({"q": query, "license_type": "modification", "source": "flickr",
                                "page_size": 20, "page": page})
    for r in json.loads(get(API + "?" + q)).get("results", []):
        if r["license"] in COMMERCIAL_OK and (r.get("width") or 0) >= 900 and (r.get("width") or 0) >= (r.get("height") or 1):
            yield {"title": r["title"], "url": r["url"], "page": r["foreign_landing_url"],
                   "licence": ("CC " + r["license"].upper() + " " + r["license_version"]).replace("CC CC0", "CC0"),
                   "author": r.get("creator") or "unknown"}


def main(n=40, out=OUT, prefix="photo"):
    sys.stdout.reconfigure(errors="replace")  # titles come in every script; the console may not have them
    os.makedirs(out, exist_ok=True)
    credits_path = os.path.join(out, "credits.json")
    credits = {}
    if os.path.exists(credits_path):
        with open(credits_path, encoding="utf-8") as f:
            credits = json.load(f)
    seen = {c["url"] for c in credits.values()}
    for other in (os.path.join(OUT, "credits.json"), os.path.join(HERE, "web", "images", "credits.json")):
        if other != credits_path and os.path.exists(other):  # a test photo must never also be a training photo
            with open(other, encoding="utf-8") as f:
                seen |= {c["url"] for c in json.load(f).values()}
    for page in range(1, 13):  # anonymous Openverse stops at 240 results a query
        for q in QUERIES:
            if len(credits) >= n:
                break
            try:
                found = list(candidates(q, page))
            except urllib.error.HTTPError as e:  # past the last page of a query
                print("  %s page %d: %s" % (q, page, e))
                continue
            for c in found:
                if len(credits) >= n:
                    break
                if c["url"] in seen:
                    continue
                seen.add(c["url"])
                try:
                    img = Image.open(io.BytesIO(get(c["url"]))).convert("RGB")
                except Exception as e:  # noqa: BLE001  (one dead link should not stop the rest)
                    print("  skipped %s: %s" % (c["url"], e))
                    continue
                i = len(credits) + 1
                while "%s_%03d" % (prefix, i) in credits:  # numbering has gaps where photos were removed
                    i += 1
                key = "%s_%03d" % (prefix, i)
                # A fresh image carries no metadata from the original file.
                Image.frombytes("RGB", img.size, img.tobytes()).save(os.path.join(out, key + ".jpg"), "JPEG", quality=90)
                credits[key] = c
                with open(credits_path, "w", encoding="utf-8") as f:  # saved as it goes, so a stop loses nothing
                    json.dump(credits, f, indent=1, ensure_ascii=False)
                print("%s  %-12s %s" % (key, c["licence"], c["title"][:60]), flush=True)
                time.sleep(1)
            time.sleep(3)  # Openverse rate-limits anonymous use
    print("%d photos in %s" % (len(credits), out))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40, *sys.argv[2:4])
