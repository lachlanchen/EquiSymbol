"""Read the open Chronicle edition as ordinary illustrated reference pages.

Only passive, hashed data from the released HTML is used. No atlas predictor,
question, ground truth, fonts, aliases or executable script accompanies the ink.
"""

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from radial.stream_shelf import Page
from . import ink, shape_names as sn, volume


FILE = Path("docs/forms.html")
CATALOG = Path("evidence/stream-v1/ancient/chronicle/plates.json")
FILES = {
    str(FILE): "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed",
    str(CATALOG): "04e93f00b013ef56c5eedaadf4d188fa5b2eb81f743e90f57e6b39794c8b04bb",
}
MARKER = b'<script type="application/json" id="pack">'
SIZES = (22, 26, 30)


def digest(data):
    return sha256(data).hexdigest()


def archive(path):
    raw = (volume.BASE / path).read_bytes()
    if digest(raw) != FILES[str(path)]:
        raise ValueError("The open reference edition has changed")
    return raw


def drawings(data):
    body, found, tail = data.partition(MARKER)
    if not body or not found or MARKER in tail or b"</script>" not in tail:
        raise ValueError("Missing or duplicate archive")
    art = json.loads(tail.partition(b"</script>")[0])["book"]["art"]
    files = {}
    for key, encoded in art.items():
        content = b64decode(encoded, validate=True)
        if digest(content) != key:
            raise ValueError("Changed illustration")
        files[key] = content
    return files


def entry(r, records):
    head = r["head"]
    if len(head) != 1:
        raise ValueError("Unexpected subject")
    figures = []
    for stage, ordinal in r["slots"].items():
        rec = records[ordinal]
        if (
            stage not in {"oracle", "bronze", "seal"}
            or rec["head"] != head
            or rec["stage"] != stage
            or rec["copyrighted"] != "False"
            or rec["license"] != "Public domain"
        ):
            raise ValueError("Inconsistent illustration address")
        figures.append(
            dict(
                c=head,
                stage=stage,
                png=rec["png"],
                drawing=rec["sha256"],
                url=rec["page"],
                source=rec["file"],
                license=rec["license"],
            )
        )
    facts = {
        k: v
        for k, v in (
            ("Mandarin", r.get("kMandarin")),
            ("definition", r.get("kDefinition")),
        )
        if v
    }
    s = dict(
        facts=facts,
        abridged=[],
        source="Unicode Unihan",
        title="Unihan_Readings.txt",
        head=head,
        location="U+%04X" % ord(head),
        id=digest(head.encode()),
    )
    return Page(head, (s,), tuple(figures), s["id"])


class Atlas:
    def __init__(self):
        src = json.loads(archive(CATALOG))
        self.notice = src["unicode_notice"]
        self.art = drawings(archive(FILE))
        self.entries = {r["head"]: entry(r, src["files"]) for r in src["entries"]}
        pngs = [f["png"] for r in self.entries.values() for f in r.pictures]
        if (
            len(self.entries) != len(src["entries"])
            or len(pngs) != len(self.art)
            or set(pngs) != self.art.keys()
        ):
            raise ValueError("The source and image catalogues disagree")

    def lookup(self, head, field="entry"):
        if field == "entry" and isinstance(head, str):
            return self.entries.get(head)
        return None

    def picture(self, item):
        return self.art[item["png"]]

    def close(self):
        pass

    def plates(self):
        for name, page in self.entries.items():
            for item in page.pictures:
                img = ink.photo(self.picture(item))
                if img.size != (128, 128):
                    raise ValueError("Wrong drawing resolution")
                yield name, img

    def alphabet(self, *, illustrated):
        """Fit no new parameters. A candidate is a page name and a physical tile."""
        tiles = list(sn.printed(sorted(self.entries)))
        if illustrated:
            for name, im in self.plates():
                for side in SIZES:
                    x = im.resize((side, side), Image.Resampling.LANCZOS)
                    norm = Image.new("L", (sn.W, sn.H), 255)
                    norm.paste(sn.grey(x), ((sn.W - side) // 2, (sn.H - side) // 2))
                    tiles.append((name, False, 255 - np.asarray(norm)))
        names, serif, shapes = zip(*tiles, strict=True)
        return sn.Alphabet.make(names, np.array(serif), np.stack(shapes))
