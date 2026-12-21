"""Typeset new pages for a worked example. No reader, detector or answer file."""

from io import BytesIO
from PIL import Image
import numpy as np
from equisymbol.visual_dialogue import atlas_book, ink
from research.ink_in_context import press
from . import study as s
from .study import c

PARCELS = {
    "en": (
        "The courier uses four pictorial seals for the same parcel. The inspection office stamped it with ~. At dispatch the clerk marked the parcel with ~. The transfer station used ~. On arrival the warehouse stamped it with ~.",
        [
            "Which mark was placed on the parcel at dispatch?",
            "Which mark did the warehouse use on arrival?",
        ],
    ),
    "zh": (
        "这件包裹在不同地点盖了四枚图章。检查站盖了 ~ 的图章。发货时，工作人员在包裹上盖了 ~ 的图章。中转站盖了 ~ 的图章。到货时，仓库在包裹上盖了 ~ 的图章。",
        ["发货时在包裹上盖了哪个图章？", "到货时仓库盖了哪个图章？"],
    ),
}
WANTED = (1, 3)
ASK = {
    "table": [
        "How many Chinese drawing requests did Convolution get right?",
        "Which row gave that count? Answer in a short phrase.",
        "In the row Pictures first, what was the adapted cost in ms?",
    ],
    "coffee": ["What utensil is next to the cup?", "咖啡杯放在什么颜色的碟子上？"],
    "water": "Show the historical forms of 水 from earliest to latest.",
    "sun": "请从晚到早展示日字的历代字形。",
    "observe": "Describe the differences between the first and last drawing in one sentence. Describe only what you can see.",
}
PAGES = {
    "table": c.BASE / "sightline/article.png",
    "coffee": c.BASE / "answer-region/coffee.png",
}
NAMES = "水日火月"
EDITION = s.A / "pages.json"


def icon(book, name):
    first = book.lookup(name).pictures[0]
    assert first["stage"] == "oracle" and first["license"] == "Public domain"
    with Image.open(BytesIO(book.picture(first))) as f:
        raw = 255 - np.asarray(f.convert("L"))
    return press.stroke(raw, 24), {
        k: first[k] for k in ("stage", "page", "png", "raster", "license")
    }


def lines(lang, line, marks):
    """One sentence per line, with the line spacing of the original printer."""
    sep = "。" if lang == "zh" else "."
    sentences = [x.strip() + sep for x in line.split(sep) if x.strip()]
    assert len(sentences) == 5
    sites = []
    full = Image.new("L", (1012, 44 + 46 * len(sentences)), 255)
    for y, sentence in enumerate(sentences):
        spans = [(i, i + 1) for i, x in enumerate(sentence) if x == "~"]
        assert len(spans) == int(y > 0)
        subset = [] if not y else [marks[y - 1]]
        doc = dict(lang=lang, key=c.digest(lang), page=sentence)
        strip, boxes = press.compose(doc, spans, subset, False)
        assert strip.size == (1012, 90)
        full.paste(strip.crop((0, 22, 1012, 68)), (0, 22 + 46 * y))
        for left, top, right, bottom in boxes:
            assert top >= 22 and bottom <= 68
            sites.append((left, top + 46 * y, right, bottom + 46 * y))
    return full, sites


def materials():
    atlas = atlas_book.Atlas()
    public = [icon(atlas, k) for k in NAMES]
    tiles = [a for a, _ in public]
    records = []
    files = {}
    for lang, (line, requests) in PARCELS.items():
        spans = [(i, i + 1) for i, ch in enumerate(line) if ch == "~"]
        assert len(spans) == len(NAMES)
        for shift in (0, 1):
            k = f"parcel-{lang}-{shift}"
            indices = [(i + shift) % 4 for i in range(4)]
            page, sites = lines(lang, line, [tiles[j] for j in indices])
            photo = page.convert("RGB")
            files[k + ".png"] = press.png(photo)
            records.append(
                dict(
                    name=k,
                    language=lang,
                    order=indices,
                    boxes=sites,
                    queries=requests,
                    expected=WANTED,
                    crop_rgb=[ink.visual_hash(photo.crop(rect)) for rect in sites],
                )
            )

    def redacted(i):
        row = records[i]
        with Image.open(BytesIO(files[row["name"] + ".png"])) as photo:
            for box in row["boxes"]:
                photo.paste("white", box)
            return ink.visual_hash(photo)

    # A different shape can have a narrower box. Remove only actual drawings.
    assert redacted(0) == redacted(1) and redacted(2) == redacted(3)
    for key in ("sun", "water"):
        files[key + ".png"] = press.png(ink.snapshot(ASK[key]))
    record = dict(
        ask=ASK,
        author="Reading desk worked examples",
        headings=list(NAMES),
        drawings=[x for _, x in public],
        rows=records,
        pages=c.pins(PAGES.values()),
        files={k: c.digest(v) for k, v in files.items()},
    )
    return record, files


def reproduce(pin):
    stored = c.read(EDITION, pin)
    c.verify(stored["pins"])
    actual, files = materials()
    assert c.orjson.loads(c.orjson.dumps(actual)) == stored["cases"]
    for n, raw in files.items():
        assert (s.A / n).read_bytes() == raw
    return stored["cases"]


def main():
    actual, files = materials()
    if EDITION.exists():
        raise FileExistsError(EDITION)
    for n, raw in files.items():
        (s.A / n).write_bytes(raw)
    binding = c.pins(
        [
            s.A / "protocol.md",
            s.R / "pages.py",
            "research/ink_in_context/press.py",
            "research/follow_ink/paper.py",
            "docs/forms.html",
            c.M / "ink.py",
            c.M / "atlas_book.py",
            *(press.paper.ROOT / x[0] for x in press.paper.FACES[2:]),
        ]
    )
    pin = c.save(EDITION, dict(cases=actual, pins=binding))
    reproduce(pin)
    print(pin)


if __name__ == "__main__":
    main()
