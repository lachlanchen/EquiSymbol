"""Inspect every source column before opening the readers or their profiles."""

from collections import Counter
import sys
import cv2
from PIL import Image, ImageDraw, ImageFont
from research.annotate_stream_plates import propose
from . import choose as d
from .choose import c

PROPOSALS = d.W / "proposals.json"
REVIEW = d.W / "review.json"
SECRET = d.W / "references.json"
PUBLIC = d.E / "review.json"


def sheets(pin):
    cv2.setNumThreads(1)
    source = c.read(d.OUT, pin)
    c.verify(source["bindings"])
    d.W.mkdir(exist_ok=True, parents=True)
    proposals = []
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19
    )
    for row, page in d.pictures(source):
        i = row["ordinal"]
        proposed = propose(row, page)
        proposals.append(proposed)
        if i % 8 == 0:
            sheet = Image.new("RGB", (8 * 232, 1000), "white")
        box = page.convert("RGB")
        for mark in proposed["hits"]:
            x, y, r, s = mark["box"]
            ImageDraw.Draw(box).rectangle((x - 1, y - 1, r, s), outline="red", width=2)
        left = i % 8 * 232
        full = box.crop((676, 0, 1044, page.height)).resize(
            (232, 955), Image.Resampling.LANCZOS
        )
        sheet.paste(full, (left, 34))
        ImageDraw.Draw(sheet).text(
            (left + 9, 9),
            f"{i}   p{row['page']}   {len(proposed['hits'])}",
            fill="black",
            font=font,
        )
        if i % 8 == 7:
            sheet.save(d.W / f"sheet-{i//8}.png")
    print(
        "boxes",
        c.save(PROPOSALS, proposals),
        Counter(len(p["hits"]) for p in proposals),
    )


def finish(pin, proposed, inspected):
    start = c.start()
    source = c.read(d.OUT, pin)
    c.verify(source["bindings"])
    proposals = c.read(PROPOSALS, proposed)
    corrections = c.read(REVIEW, inspected)
    assert len(proposals) == len(source["cases"]) == len(corrections) == 64
    rows = []
    stats = {}
    for (row, page), raw, observation in zip(
        d.pictures(source), proposals, corrections, strict=True
    ):
        assert raw == propose(row, page)
        i = row["ordinal"]
        assert i == observation["ordinal"] == len(rows)
        boxes = observation.get("boxes", [h["box"] for h in raw["hits"]])
        labels = observation["labels"]
        assert len(labels) == len(boxes) and all(
            s is None or s.strip() == s and len(s) > 0 for s in labels
        )
        for x, y, r, s in boxes:
            assert 0 <= x < r <= page.width and 0 <= y < s <= page.height
        assert all(x[1] < y[1] for x, y in zip(boxes, boxes[1:]))
        rows.append(dict(ordinal=i, png=row["png"], labels=labels, boxes=boxes))
        tally = stats.setdefault(row["book"], Counter())
        tally.update(
            pages=1,
            drawings=len(boxes),
            corrected_geometry=int("boxes" in observation),
            unreadable=labels.count(None),
        )
    meta = dict(
        bindings={
            **c.pins((d.R / "review.py", "research/annotate_stream_plates.py")),
            str(d.OUT): pin,
        },
        pages=stats,
        proposals=proposed,
        reviewed=inspected,
        private=c.save(SECRET, rows),
        sheets=[c.sha(d.W / f"sheet-{i}.png") for i in range(8)],
        basis="visual model inspection of rulings, marks and printed labels before reader outputs",
        cost=c.cost(start),
    )
    print("review", c.save(PUBLIC, meta), stats)


if __name__ == "__main__":
    if sys.argv[1] == "sheets":
        sheets(*sys.argv[2:])
    elif sys.argv[1] == "finish":
        finish(*sys.argv[2:])
    else:
        raise ValueError("Choose sheets or finish")
