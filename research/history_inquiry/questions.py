"""Bind printed questions. Keep private answer and shape records separate."""

from collections import Counter
from io import BytesIO
from itertools import pairwise
from zipfile import ZipFile, ZIP_STORED
import sys

from PIL import Image
from equisymbol.visual_dialogue import ink
from radial.stream_folio import png

from . import study as t
from .study import c

KEY = "f7fc29054388dc77ae9b49ac944af90b3c3505d9a056a42fecc22ca2a9f1e933"
RESERVED = "812ba176333124f209128242f056ee22cfc8594144f110e81459a0ba742946c9"
STAGE = "questions"
FRAMES = ("standard", "changed", "named")
PRINT = "requests.zip"


def read_packet(q, z, i, arm):
    name = f"{i}/{arm}.png"
    blob = z.read(name)
    assert c.digest(blob) == q["images"][i][arm]
    with Image.open(BytesIO(blob), formats=["PNG"]) as src:
        src.load()
        return src.convert("RGB")


def main(pin):
    assert pin == RESERVED
    tick, bind = t.begin(
        STAGE,
        t.R / "questions.py",
        t.path("reservation"),
        "equisymbol/visual_dialogue/ink.py",
        "radial/stream_folio.py",
    )
    roster = t.read("reservation", pin)
    previous = c.read(t.file(roster, "proposals.json"))
    annotations = c.read(t.W / "review.json", KEY)
    images = []

    def encode(out):
        with ZipFile(out, "w", compression=ZIP_STORED) as z:
            for i, (s, k, r) in enumerate(
                zip(roster["cases"], previous, annotations, strict=True)
            ):
                assert (
                    s["png"] == k["png"] == r["png"]
                    and r["ordinal"] == i == s["ordinal"]
                )
                assert s["id"] == k["page"]
                word, text = r["head"], r["question"]
                assert len(word) == 1 and text.count(word) == 1 and 0 < len(text) <= 160
                assert any(c.isascii() and c.isalpha() for c in text) == (
                    s["language"] == "en"
                )
                assert r["answers"] and all(a and a not in text for a in r["answers"])
                assert r["eligible"] and len(r["boxes"]) == len(r["labels"]) <= 8
                assert (r["boxes"] != [x["box"] for x in k["hits"]]) == r["corrected"]
                w, h = s["size"]
                assert all(
                    0 <= x < u <= w and 0 <= y < v <= h for x, y, u, v in r["boxes"]
                )
                assert all(a[3] <= b[1] for a, b in pairwise(r["boxes"]))
                assert all(ink.supported(text, f) for f in [False, True])
                images.append({})
                for label in FRAMES:
                    change = label == "changed"
                    pic = ink.snapshot(
                        word if label == "named" else text,
                        serif=change,
                        damage=1 + (i * 17) % 26 if change else 0,
                    )
                    blob = png(pic)
                    images[-1][label] = c.digest(blob)
                    z.writestr(f"{i}/{label}.png", blob)

    files = {"review.json": KEY, PRINT: c.install(t.W / PRINT, encode)}
    assert len(images) == 48 and len({x["standard"] for x in images}) == 48
    with ZipFile(c.check(t.W / PRINT, files[PRINT])) as z:
        assert len(z.namelist()) == 144
        for i in range(len(images)):
            for j in FRAMES:
                read_packet(dict(images=images), z, i, j)
    t.publish(
        STAGE,
        tick,
        bind,
        reservation=pin,
        files=files,
        images=images,
        unique_headings=len(set(a["head"] for a in annotations)),
        forms=sum(len(r["labels"]) for r in annotations),
        corrections=sum(int(r["corrected"]) for r in annotations),
        language=Counter(a["language"] for a in roster["cases"]),
        labels=Counter(v for r in annotations for v in r["labels"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
