"""Independently replay all choices and visual citations before seeing any answer label."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
import torch
from equisymbol.answer_runs import decoder
from equisymbol.letter_parts import camera, port
from equisymbol.open_quote.pages import Book
from equisymbol.studio_ink.typeset import literal
from research.marked_paragraphs import capture
from . import course, fit, print_pages, read, write, study as s
from .study import c

CODE = [*write.CODE, s.R / "reopen.py", s.M / "letter_parts/port.py"]


class Packets:
    def __init__(self, stream):
        self.archive = stream
        self.seen = set()

    def packet(self, key):
        self.seen.add(key + ".eqr")
        value = capture.get(self.archive, key)
        assert c.digest(value.eqr) == key
        return value

    def products(self, digest):
        self.seen.add(digest + ".bin")
        raw = self.archive.read(digest + ".bin")
        assert c.digest(raw) == digest
        return np.frombuffer(raw, dtype="<f4").reshape(3, -1, write.prior.WIDTH)

    def check(self):
        assert len(self.seen) == len(self.archive.namelist()) and self.seen == set(
            self.archive.namelist()
        )


def logits(kind, state, data):
    if data is None:
        return np.zeros(1)
    a, b, alone = data.astype(float)
    features = {"change": b - a, "before": alone, "after": b}[kind]
    coefficient = state.w[:-1] / state.scale
    # Reordered to avoid reusing the serving path.
    return np.r_[
        0.0, features @ coefficient + (state.w[-1] - np.dot(coefficient, state.mean))
    ]


def confirm(record, row, states, replies):
    data = None
    if record["products"]:
        data = replies.products(record["products"])
        assert data.shape[1] == len(row["boxes"])
        assert c.digest(data[2].tobytes()) == record["prefix"]
        assert float(np.max(np.abs(data[2] - data[0]))) == record["drift"]
    delta = 0.0
    for mode, state in states.items():
        actual = record["gates"][mode]
        expected = logits(mode, state, data)
        p = np.exp(expected - expected.max())
        p /= p.sum()
        pick = max(range(len(p)), key=expected.__getitem__)
        assert len(expected) == len(actual["values"]) == len(actual["distribution"])
        assert (pick - 1 if pick else None) == actual["index"]
        delta = max(
            delta,
            float(np.abs(expected - actual["values"]).max()),
            float(np.abs(p - actual["distribution"]).max()),
            abs(p[pick] - actual["probability"]),
        )
        if pick == 0:
            assert record["arms"]["writer"] == record["arms"][mode]
    assert delta < 1.0e-8
    return delta


def writer(book, source, q, rec, plain):
    native = book.open(source.eqr, q.eqr)
    if rec["status"] == "width":
        assert not native.inspect(source.eqr, q.eqr).within
        return
    frame = decoder.Frames.see(native, source.eqr, q.eqr)
    assert rec["steps"] == len(frame.example.line)
    mapping = rec["register"]
    assert (
        mapping["size"] == len(native.physical)
        and mapping["overflow"] == native.overflow
    )
    assert rec["decisions"]
    actions = []
    n = 0
    for j, d in enumerate(rec["decisions"]):
        k = d["action"]
        assert (
            d["start"] == n
            and 0 <= k < len(native.abc.paths)
            and 0 <= d["probability"] <= 1
        )
        if not k:
            assert j == len(rec["decisions"]) - 1
        else:
            n += len(native.abc.paths[k])
        assert d["end"] == n
        actions.append(k)
    assert plain["stop"] == ("limit" if actions[-1] else "eos")
    hits = frame.locate(actions)
    assert plain["interval"] == (list(hits[0]) if hits else None)
    assert n == plain["glyphs"]
    for i in range(len(rec["candidates"])):
        assert frame.example.line[rec["candidates"][i]] == rec["addresses"][i]
    if n:
        cells = tuple(k for a in actions if a for k in native.abc.paths[a])
        assert all(frame.example.page[lo:hi] == cells for lo, hi in hits)
        assert mapping["returned"] == sum(k >= book.first for k in cells)
        assert c.digest(native.ink.packet(cells)) == plain["packet"]
        # This study's writer names marks through the actual request-local alphabet.
        # The GUI can additionally suggest a spelling from a larger lexicon.
        assert "".join(native.ink.names[k] for k in cells) == plain["text"]


def replay(source, photo, row, rec, replies, counter):
    assert set(rec["arms"]) == set(write.ARMS)
    for name, out in rec["arms"].items():
        counter["responses"] += 1
        if not out["packet"]:
            assert not out["quote"] and not out["text"] and out["interval"] is None
            assert out["status"] in ("width", "camera", "declined")
            assert out["stop"] == ("eos" if out["status"] == "declined" else None)
            counter["empty"] += 1
            continue
        counter["outputs"] += 1
        a, b = out["interval"]
        reply = replies.packet(out["packet"])
        quote = replies.packet(out["quote"])
        assert reply.reading == reply.original == quote.reading
        assert 0 <= a < b <= len(source) and source.select(a, b) == quote
        assert b - a == out["glyphs"] == len(reply)
        assert out["status"] == ("limit" if out["stop"] == "limit" else "answer")
        names = [port.meaning(g) for g in reply.reading.cells]
        shown = "".join(w or "\ufffc" for w in names)
        if shown != out["text"]:
            assert len(shown) == len(out["text"])
            assert all(x == y or y == "\ufffc" for x, y in zip(shown, out["text"]))
            counter["supplemental_display"] += 1
        counter["unknown"] += out["text"].count("\ufffc")
        counter["marks"] += len(reply)
        j = rec["gates"].get(name, {}).get("index")
        if j is not None:
            assert out["stop"] == "single_selection" and len(reply) == 1 and j >= 0
            assert out["text"] == "\ufffc" and row["positions"][j] == a and quote == reply
            box = row["cuts"][a]
            fragment = photo.crop(box)
            g = reply.reading.cells[0]
            assert g.rgba == fragment.tobytes() and (g.width, g.height) == fragment.size
            counter["direct"] += 1
        else:
            assert out["stop"] in ("eos", "limit")
            assert out == rec["arms"]["writer"]


def review(book, requests, images, records, states, pictures, views, replies):
    maximum = 0.0
    counter = Counter()
    for i, (v, row) in enumerate(zip(requests, images, strict=True)):
        assert row["photo"] == v["photo"] and (v["index"], v["printing"]) == divmod(
            i, 2
        )
        image = camera.picture(print_pages.compose.get(pictures, v["photo"]))
        counter["images"] += 1
        source = None
        if row.get("page"):
            source = views.packet(row["page"])
            counter["source_cells"] += camera.witness(image, source, row["cuts"])
            assert len(source) == row["glyphs"]
            for j, box in zip(row["positions"], row["boxes"], strict=True):
                assert capture.block(row["cuts"][j], source.original.cells[j]) == box
            counter["pages"] += 1
        for j, (ask, key) in enumerate(zip(v["asks"], row["questions"], strict=True)):
            question = views.packet(key)
            assert question == literal(ask)
            rec = records[2 * i + j]
            assert (i, j) == (rec["ordinal"], rec["j"])
            assert (
                rec["photo"] == row["photo"]
                and rec["question"] == key
                and rec["page"] == row.get("page")
            )
            maximum = max(maximum, confirm(rec, row, states, replies))
            if source is not None:
                writer(book, source, question, rec, rec["arms"]["writer"])
            else:
                assert rec["status"] == "camera"
            replay(source, image, row, rec, replies, counter)
            counter["requests"] += 1
        if (i + 1) % 100 == 0:
            print(i + 1, counter["outputs"], flush=True)
    views.check()
    replies.check()
    return maximum, counter


def main(pin):
    t, b = s.begin("reopen", *CODE, c.check(s.path("write"), pin))
    torch.set_num_threads(1)
    closure = s.read("write", pin)
    observed = s.read("read", closure["read"])
    learned = s.read("fit", closure["fit"])
    originals = s.read("print", closure["source"])
    assert closure["source"] == observed["source"] == learned["source"]
    assert closure["fit"] == observed["fit"]
    requests = list(s.rows(originals, print_pages.HELD))
    images = list(s.rows(observed, read.DATA))
    replies = list(s.rows(closure, write.ROWS))
    weights = {k: fit.load(learned, k) for k in write.POLICIES}
    assert len(requests) == len(images) == 676 and len(replies) == 1352
    book = Book(course.marks.extend(course.structure.tapes()))
    with ZipFile(s.file(originals, print_pages.DRAW)) as photos, ZipFile(
        s.file(observed, read.PAGES)
    ) as pages, ZipFile(s.file(closure, write.REPLIES)) as archive:
        delta, counts = review(
            book,
            requests,
            images,
            replies,
            weights,
            photos,
            Packets(pages),
            Packets(archive),
        )
    assert counts["responses"] == 5408 and counts["requests"] == 1352
    assert counts["direct"] == sum(closure["direct"].values())
    print(dict(counts), delta, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        write=pin,
        fit=closure["fit"],
        read=closure["read"],
        source=closure["source"],
        maximum_drift=delta,
        totals=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
