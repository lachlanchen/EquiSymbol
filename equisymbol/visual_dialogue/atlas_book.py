"""Read the already distributed public-domain and CC0 reference plates.

Only the data element of the signed, offline atlas is read. No scripts, aliases,
glosses, example questions, neural state or stored replies participate.
"""

from base64 import b64decode
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from radial.stream_shelf import Page
from . import volume, reference_book

PUBLIC = volume.BASE / "docs/forms.html"
PIN = "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed"
EDITIONS = ("commons", "expanded", "fit")
STAGES = ("oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical")
TAG = b'<script type="application/json" id="pack">'


def verified(path):
    body = Path(path).read_bytes()
    if sha256(body).hexdigest() != PIN or body.count(TAG) != 1:
        raise ValueError("Expected the original public atlas")
    data = body.partition(TAG)[2].partition(b"</script>")[0]
    return json.loads(data)["book"]


class Atlas:
    """Exact heading lookup. The original source label accompanies each image."""

    identity = PIN

    def __init__(self, path=PUBLIC):
        records = verified(path)
        self.entries = {}
        self.images = {}
        counts = Counter()
        seen = set()
        for r in records["rows"]:
            title = r["head"]
            if title in self.entries or not volume.han(title):
                raise ValueError("Unexpected public heading")
            pictures = []
            for key, i in zip(STAGES, r["fields"], strict=True):
                if i is None:
                    continue
                if i in seen:
                    raise ValueError("Duplicate artwork reference")
                seen.add(i)
                ref = records["refs"][i]
                if ref["license"] not in ("CC0", "CC0 1.0", "Public domain") or not ref[
                    "page"
                ].startswith("https://commons.wikimedia.org/wiki/File:"):
                    raise ValueError("Missing credit or unsupported terms")
                h = ref["png"]
                raw = b64decode(records["art"][h], validate=True)
                if sha256(raw).hexdigest() != h:
                    raise ValueError("Altered public drawing")
                self.images[h] = raw
                counts[key] += 1
                pictures.append(dict(ref, c=title, stage=key))
            if not pictures:
                raise ValueError(
                    "Public index should have at least one illustrated item"
                )
            self.entries[title] = Page(title, (), tuple(pictures), title)
        self.counts = dict(counts)
        if (
            len(self.entries) != 1628
            or seen != set(range(3476))
            or set(records["art"]) != set(self.images)
        ):
            raise ValueError("Incomplete public atlas")

    def lookup(self, head, field="entry"):
        return self.entries.get(head) if field == "entry" else None

    def picture(self, item):
        h = item["png"]
        raw = self.images[h]
        with Image.open(BytesIO(raw), formats=["PNG"]) as im:
            if (
                im.mode != "L"
                or im.size != (128, 128)
                or sha256(im.tobytes()).hexdigest() != item["raster"]
            ):
                raise ValueError("Public plate pixels differ")
        return raw


def open_book(name="commons"):
    if name == "commons":
        return nullcontext(Atlas())
    if name == "expanded":
        return reference_book.open_book()
    if name == "fit":
        return volume.library()
    raise ValueError("Unknown illustrated edition")
