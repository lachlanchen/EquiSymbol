"""Recover each model input from the archived glyphs. Never replay decisions from text."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile
import sys
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import surface, glyph_citations as gc, columns, library
from research.visual_dialogue import common as c, responses
from research.visual_library import ledger
from . import study as s, write


def decode(z, seen, cell, table, *, pictured=True, limit=192):
    if cell["input"] != ledger.summary(table):
        raise ValueError("Different visible sheet")

    def raw(key):
        h = cell["answer"][key]
        data = z.read(h + ".eqg")
        assert c.digest(data) == h
        pkt = Carrier.receive(lexicon(), data)
        if pkt.corrections:
            raise ValueError("Inexact packet")
        seen.add(h)
        return pkt

    stroke = raw("marks").ink.cells
    shown = raw("packet").payload
    pen = gc.Pen(table, pictured=pictured)
    r = cell["answer"]["record"]
    j = 0
    for label, n, ties in r["boundaries"]:
        if n < 0 or ties < 1 or label not in ("word", "picture", *c.STOP):
            raise ValueError("Invalid boundary")
        step = surface.Stroke(Folio(stroke[j : j + n]), label, ties)
        j += n
        pen.observe(step)
    if (
        j != len(stroke)
        or not 1 <= len(pen.inputs) <= limit
        or not (pen.closed or len(pen.inputs) == limit)
    ):
        raise ValueError("Incomplete physical path")
    out = pen.finish()
    if out.mixed.packet.payload != shown or c.orjson.loads(
        c.orjson.dumps(out.record())
    ) != {k: cell[k] for k in ("mode", "inputs")} | dict(
        citations=cell["sites"], record=r
    ):
        raise ValueError("Changed marks, feedback or closing decision")
    return out


def check(info):
    data = s.read("data", info["data"])
    source = write.read_sources(data)
    answers = list(c.consume(s.W / "answers.jsonl.gz", info["outputs"]))
    counts = Counter()
    seen = set()
    parity = Counter()
    with ExitStack() as stack:
        books = write.banks(stack)
        z = stack.enter_context(ZipFile(c.check(s.W / "packets.zip", info["archive"])))
        for row, record in zip(source, answers, strict=True):
            assert row["rank"] == record["rank"] and len(record["turns"]) == 2
            book = books[row["pool"]]
            given, moved = write.supplied(row, book)
            for q, turn in zip(row["questions"], record["turns"], strict=True):
                assert (
                    q["photo"] == turn["photo"]
                    and turn["title"]["limit"] == columns.MAX_TITLE
                )
                head = responses.replay(z, turn["title"], seen)
                page, status = library.read_page(book, head)
                same = page is not None and ledger.summary(page) == row["supplied"]
                assert same == turn["shared"] and status == turn["status"]
                counts["requests"] += 1
                counts["opened"] += page is not None
                counts["shared"] += same
                assert set(turn["methods"]) == set(s.MODES)
                for mode, views in turn["methods"].items():

                    def inspect(name, tab):
                        out = decode(
                            z, seen, views[name], tab, pictured=name != "digits"
                        )
                        counts["physical"] += 1
                        counts["steps"] += len(out.inputs)
                        counts["originals"] += len(out.citations)
                        counts["caps"] += out.mixed.stop == "cap"
                        return out

                    assert (views["actual"] is None) == (page is None)
                    first = inspect("actual", page) if page else None
                    if same:
                        assert views["actual"] == views["supplied"]
                    supplied = first if same else inspect("supplied", given)
                    inspect("moved", moved)
                    assert (row["index"] < 8) == (views["digits"] is not None)
                    if row["index"] < 8:
                        ordinary = inspect("digits", given)
                        parity["n"] += 1
                        parity["inputs_equal"] += ordinary.inputs == supplied.inputs
                        parity["stops_equal"] += (
                            ordinary.mixed.stop == supplied.mixed.stop
                        )
                        parity["has_citation"] += bool(supplied.citations)
                        parity["projected_text_equal"] += ordinary.text(
                            given
                        ) == supplied.text(given, address=True)
                        parity["has_ties"] += any(
                            a.ties > 1
                            for a in ordinary.mixed.path + supplied.mixed.path
                        )
                        if ordinary.inputs == supplied.inputs:
                            assert ordinary.text(given) == supplied.text(
                                given, address=True
                            )
    assert len(z.namelist()) == len(seen) == info["packet_count"] and set(
        z.namelist()
    ) == {h + ".eqg" for h in seen}
    assert dict(counts) == info["counts"] and parity["n"] == 64
    return source, answers, parity


def main(pin):
    start = s.begin("sealed")
    info = s.read("write", pin)
    source, answers, parity = check(info)
    assert len(source) == len(answers)
    s.publish(
        "sealed",
        start,
        info["bindings"] | s.bind(s.path("write"), s.R / "seal.py"),
        write=pin,
        counts=info["counts"],
        parity=parity,
        all_physical=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
