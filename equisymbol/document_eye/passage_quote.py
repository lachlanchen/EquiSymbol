"""Verified passage quotations through the same browser and local clients."""

from math import isfinite
from . import pages, runtime, shape_reply
from equisymbol.visual_dialogue import reading


def envelope(result):
    r = result.report
    assets = {k: v for k, v in result.files.items() if k != "reading.json"}
    if {k: pages.sha(v) for k, v in assets.items()} != r["hashes"]:
        raise ArithmeticError("Reply files changed")
    place = r["location"]
    start, end = place["answer"]
    i, j = place["quotation"]
    a, b = place["evidence"]
    if not (
        r["task"] == "navigate"
        and r["stop"] == "interval"
        and 0 <= i <= start < end <= j <= r["marks"]
        and 0 <= a < b <= r["marks"]
        and 0 < end - start == r["length"] <= 48
        and j - i <= 224
        and b - a <= 224
        and place["windows"] >= 1
        and isfinite(place["log_joint"])
        and place["log_joint"]
        <= place["log_window"] + 1e-12
        <= place["log_evidence"] + 2e-12
    ):
        raise ArithmeticError("Malformed quotation endpoints")
    strips = {}
    for k in ("source", "question", "answer"):
        encoded = assets[k + ".eqg"]
        stream = reading.opaque(encoded)
        boxes = r["positions"] if k == "answer" else r["fields"][k]["boxes"]
        runtime.verify(encoded, assets[k + ".png"], boxes, stream)
        strips[k] = stream.cells
    if not (
        len(strips["source"]) == r["marks"]
        and 1 <= len(strips["question"]) <= 80
        and strips["answer"] == strips["source"][start:end]
        and r["boxes"] == r["fields"]["source"]["boxes"][start:end]
    ):
        raise ArithmeticError("Quotation is not present at the nominated interval")
    return runtime.Envelope(
        dict(
            r,
            mode="navigate",
            format="EquiSymbol/Quotation/1",
            sha256=r["hashes"],
            complete=True,
        ),
        assets,
    )


class Search:
    def __init__(self, reader):
        self.reader = reader

    def __call__(self, source, q):
        return envelope(
            self.reader.read(shape_reply.field(source), shape_reply.field(q))
        )


def open_search(desk=None):
    from equisymbol.reading_on import quote

    from equisymbol.reading_on.long_grid import Column
    from dataclasses import replace

    reader = quote.load(desk.net if desk else None)
    return Search(replace(reader, base=Column(reader.base)))
