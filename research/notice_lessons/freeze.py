"""Reopen every response and locate each selected crop without using gold spans."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile
import sys
from PIL import Image
from equisymbol import linked_question as stream
from . import study as s
from .study import c
from .emit import FILES


def validate(z, raw, doc, panel):
    archive = set(z.namelist())
    assert len(archive) == len(z.namelist()) == doc["packets"]
    seen = set()

    def read(file, k, extension):
        data = file.read(k + extension)
        assert c.digest(data) == k
        return data

    @lru_cache(256)
    def strip(k):
        seen.add(k + ".eqg")
        return stream.marks(read(z, k, ".eqg"), 4096)

    @lru_cache(4)
    def page(k):
        with Image.open(BytesIO(read(raw, k, ".png"))) as im:
            assert im.format == "PNG"
            return im.convert("RGBA")

    @lru_cache(8)
    def typed(text):
        return stream.marks(text, 4096)

    def evidence(q, a, image):
        i, j = a["start"], a["stop"]
        assert 0 <= i < j <= len(q)
        pieces = strip(a["source"])
        assert len(pieces) == j - i
        if image is None:
            assert a["boxes"] is None and pieces.cells == q.cells[i:j]
            return 0
        for cell, box in zip(pieces.cells, a["boxes"], strict=True):
            x, y, r, b = box
            assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
            crop = image.crop(box)
            assert (
                crop.size == (cell.width, cell.height) and crop.tobytes() == cell.rgba
            )
        return j - i

    requests = list(s.rows(panel, "inputs.gz"))
    names = {key + ".png" for spec in requests for key in spec["png"].values() if key}
    assert names == set(raw.namelist()) and len(names) == len(raw.namelist())
    for name in names:
        read(raw, name[:-4], ".png")
    source = iter(s.rows(doc, FILES[0]))
    counts = {}
    for mode in s.VIEWS:
        stats = Counter()
        for i, u in enumerate(requests):
            row = next(source)
            assert (row["view"], row["i"], row["id"]) == (mode, i, u["id"])
            status = row["status"]
            assert status in ("ok", "question", "page", "field", "unprinted")
            stats[status] += 1
            if status != "ok":
                assert "arms" not in row
                continue
            q = strip(row["page"])
            ask = strip(row["prompt"])
            assert len(q) == row["length"] and 1 <= len(ask) <= 256
            if mode == "typed":
                assert typed(u["page"]) == q and stream.marks(u["question"]) == ask
                image = None
            else:
                image = page(u["png"]["page"])
            actions = row["arms"]
            assert set(actions) == set(s.ARMS)
            for k, a in actions.items():
                assert 0 <= a["probability"] <= 1.0001
                if a["action"] == "declined":
                    assert k == "original" and "answer" not in a
                    stats["declined"] += 1
                    continue
                pred = strip(a["answer"])
                if a["action"] == "quote":
                    assert q.cells[a["start"] : a["stop"]] == pred.cells
                    stats["crops"] += evidence(q, a, image)
                    stats["quotes"] += 1
                    if k in ("original", "initial", "limited"):
                        assert len(pred) <= 96
                else:
                    assert k == "original" and a["action"] in (
                        "literal",
                        "read",
                        "complement",
                        "sum",
                        "difference",
                    )
                    for p in a["operands"]:
                        stats["crops"] += evidence(q, p, image)
                    stats["arithmetic"] += 1
            if not i % 500:
                print(mode, i, flush=True)
        assert (
            stats["quotes"] + stats["declined"] + stats["arithmetic"] == 5 * stats["ok"]
        )
        counts[mode] = dict(stats)
    assert next(source, None) is None and archive == seen
    assert len(requests) * len(s.VIEWS) == doc["records"] == 7618
    return counts


def confirm(pin):
    verified = s.read("freeze", pin)
    assert verified["verified"]
    predictions = s.read("read", verified["read"])
    for k in FILES:
        s.file(predictions, k)
    panel = s.read("selection", predictions["selection"])
    s.file(panel, "inputs.gz")
    s.file(panel, "inputs.zip")
    return predictions, panel


def main(pin):
    tick, b = s.begin(
        "freeze",
        s.path("read"),
        s.R / "emit.py",
        s.R / "freeze.py",
        s.E / "linked_question.py",
    )
    d = s.read("read", pin)
    panel = s.read("selection", d["selection"])
    assert d["verified"] and set(d["files"]) == set(FILES)
    with ZipFile(s.file(d, FILES[1])) as copies, ZipFile(
        s.file(panel, "inputs.zip")
    ) as inputs:
        n = validate(copies, inputs, d, panel)
    s.finish("freeze", tick, b, read=pin, counts=n, files=d["files"], verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
