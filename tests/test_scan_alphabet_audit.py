from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image
import pytest
import torch

from research.scan_alphabet import grade as g, capture as p, seal
from test_scan_alphabet import fixture
from test_inline_glyphs import drive

s, c = p.s, p.c


def test_assignment():
    f = fixture()
    ref = dict(boxes=[it.original.box for it in f.items], labels=["甲", "乙", "甲"])
    match = g.positions(ref, f.evidence(), f.plane.size)
    assert list(match.values()) == [0, 1, 2]
    q = dict(language="zh", prompt="Q", kind="triple", labels=["甲", "い", "甲"])
    h, j, k = list(match)
    item = dict(
        marks=[h, h], sequence=["drawing", "drawing"], stop=True, packet="example"
    )
    assert g.evaluate(q, ref, match, item)["exact"]
    assert not g.evaluate(q, ref, match, dict(item, marks=[k, h]))["exact"]
    assert not g.evaluate(q, ref, match, dict(item, stop=False))["exact"]
    assert not g.evaluate(dict(q, labels=["丙"]), ref, {}, dict(stop=False))["exact"]
    for n in range(1, 4):
        cam = f.evidence()
        cam["turns"] = n
        for r in cam["items"]:
            r["original"]["box"] = g.turn(r["original"]["box"], f.plane.size, n)
        assert g.positions(ref, cam, f.plane.size) == match


def test_integrity():
    f = fixture()
    assert seal.reconstruct(f.plane, f.evidence(), "horizontal").items == f.items
    wrong = f.plane.copy()
    wrong.putpixel(f.items[1].original.box[:2], (44, 88, 22))
    with pytest.raises(ValueError):
        seal.reconstruct(wrong, f.evidence(), "horizontal")
    z = BytesIO()
    seen = set()
    table = f.arrange().table
    with ZipFile(z, "w") as out:
        pen = s.library.Pen(table)
        pen.write([0.0, 3.0, 1.0, 1.0])
        pen.write([3.0, 2.0, 1.0, 1.0])
        q = SimpleNamespace(hash="q")
        named = p.large(out, seen, q, pen.finish())
        ink = s.inline.Pen(table)
        for code in [
            *ink.index.joint.alphabet.encode("金文"),
            ink.ids.pictures[0],
            s.inline.prompt.END,
        ]:
            ink.step(drive(code))
        rec = p.large(out, seen, q, ink.finish())
        pointer = SimpleNamespace(signals=lambda x: torch.eye(5)[[2, 0, 4, 0]] * 30.0)
        bank = s.Folio(tuple(r.ink for r in table.rows))
        mem = p.Memory(bank, range(3), torch.eye(3))
        small = p.small(out, seen, pointer, mem, None)
    found = set()
    with ZipFile(z) as inp:

        def read(record, arm, mixed):
            return seal.restore(
                inp, found, arm, table, c.orjson.loads(seal.serial(record)), mixed
            )

        assert read(named, "vertical", False)["marks"] == [table.rows[0].ink.digest]
        answer = read(rec, "horizontal", True)
        assert read(small, "compact", False)["marks"] == [
            r.ink.digest for r in table.rows[::2]
        ]
        assert answer["words"] == ["金文"] and answer["sequence"] == ["text", "drawing"]
        question = dict(language="zh", prompt="q", kind="mixed")
        reference = dict(labels=["金文"], boxes=[f.items[0].original.box])
        assert g.evaluate(question, reference, {answer["marks"][0]: 0}, answer)["exact"]
        assert not g.evaluate(
            dict(question, language="en"), reference, {answer["marks"][0]: 0}, answer
        )["exact"]
        assert seen == found
        named["record"]["logits"] = [[2.0, 1.0, 1.0, 1.0]]
        with pytest.raises(ValueError):
            read(named, "vertical", False)


def test_no_column():
    f = fixture()
    page = Image.new("RGB", f.plane.size, "white")
    reader = SimpleNamespace(
        read=lambda png: replace(f, items=(), plane=page, status="no_column")
    )
    tile = p.palette()
    record = p.page(None, set(), s.png(page), 0, "compact", reader, tile, None)
    r = dict(ordinal=0, png=record["source"], questions=record["prompts"])
    assert all(
        not t["stop"]
        for t in seal.check_page(None, set(), page, "compact", r, record, tile)
    )
    assert p.implementation()


def test_pooled_numbers_and_cyclic_rotation(monkeypatch):
    f = fixture()
    q = p.d.questions(0)
    ref = dict(
        png="fake",
        ordinal=0,
        boxes=[it.original.box for it in f.items],
        labels=[q[0]["labels"][0], "乙", "丙"],
    )
    tiles = p.palette()
    png = s.png(f.plane)
    latched = SimpleNamespace(read=lambda data: f)
    monkeypatch.setattr(p, "tick", lambda gpu: 0.0)

    def issue(net, update, writer, board, questions, *, mixed=False):
        outputs = []
        for q in questions:
            obs = SimpleNamespace(hash=s.ink.visual_hash(s.ink.snapshot(q)))
            if mixed:
                pen = s.inline.Pen(board.table)
                for step in [
                    *pen.index.joint.alphabet.encode(ref["labels"][0]),
                    pen.ids.pictures[0],
                    s.inline.prompt.END,
                ]:
                    pen.step(drive(step))
            else:
                pen = s.library.Pen(board.table)
                pen.write([1.0, 4.0, 1.0, 0.0])
                pen.write([2.0, 0.0, 0.0, 0.0])
            outputs.append((obs, pen.finish()))
        return outputs

    monkeypatch.setattr(s, "write", issue)
    answers = {}
    for arm in ("horizontal", "rotate"):
        raw = BytesIO()
        with ZipFile(raw, "w") as z:
            rec = p.page(z, set(), png, 0, arm, latched, tiles, (None, None, None))
        rec = c.orjson.loads(seal.serial(rec))
        src = dict(ordinal=0, png=rec["source"], questions=rec["prompts"])
        with ZipFile(raw) as z:
            outcomes = seal.check_page(z, set(), f.plane, arm, src, rec, tiles)
        answers[arm] = [dict(source="fake", turns=outcomes, camera=rec["camera"])]
        if arm == "horizontal":
            assert len(outcomes) == 8
    for arm in ("compact", "shift"):
        answers[arm] = answers["rotate"]
    for arm in ("spelling", "vertical"):
        answers[arm] = answers["horizontal"]
    row = g.row(
        dict(ordinal=0, png="fake", book="A", page=1, size=f.plane.size), ref, answers
    )
    seqs = row["arms"]
    assert seqs["horizontal"][0]["exact"] and not seqs["rotate"][0]["exact"]
    assert seqs["horizontal"][6]["exact"] and not seqs["horizontal"][7]["exact"]
    rows = [dict(row, book=b) for b in p.d.BOOKS for _ in range(32)]
    stats = g.paired(rows)
    assert stats["named"]["vertical"]["interval"] == [0.0, 0.0]
    assert stats["mixed"]["vertical"]["interval"] == [0.0, 0.0]
    assert g.totals(rows)["mixed"]["horizontal"]["all"]["exact"] == 64
    g.passes({b: g.totals(rows) for b in p.d.BOOKS}, stats)
