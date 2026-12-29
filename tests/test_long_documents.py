"""End-to-end invariants for private-source PDF reading, using artificial marks."""

from types import SimpleNamespace as Box
import json
from zipfile import ZipFile
import io
import numpy as np
import pytest
from PIL import Image

from equisymbol.document_eye import routes, index as ix, shelf, pages, observe
from research.long_documents import (
    score,
    write,
    rank,
    check,
    encode,
    reserve,
    study as d,
)
from research.reading_paths import parity


def line(*labels):
    t = observe.blank(len(labels))
    t[:, 0] = labels
    return t


def make():
    cells = [line(1, 7), line(2, 3, 5), line(4, 6)]
    ink = [f"{j:064x}" for j in range(3)]
    model = ix.Ranker(np.zeros(21), np.ones(21), np.ones(21))
    volume = Box(
        stamp="one",
        pin=None,
        method="full",
        models={"full": model},
        identities=ink,
        index=ix.Index.build(cells),
    )
    cube = np.eye(3, 2048, dtype=np.float32)
    reader = Box(
        stamp="one",
        question=lambda q: Box(
            picture=Image.new("RGB", (20, 20)), key="q", view=Box(marks=cells[1])
        ),
    )
    net = Box(encode=lambda pic, query: (cube[1], {}))
    finder = routes.Finder(
        shelf.Shelf([("doc", volume)]),
        frames=routes.Frames(tuple(ink), cube),
        encoder=net,
    )
    return finder, reader, volume, cells


def test_answer_one_based_and_grouped():
    finder, reader, book, cells = make()
    for method in routes.METHODS:
        for name in (None, "doc"):
            t = finder.search(reader, "what", method=method, book=name)
            first = t.entry()
            assert first["page"] == 2 and first["rgb"] == book.identities[1]
            assert t.work["ties"] == 1 and t.work["supported"]
    raw, _ = finder.optical(cells[1])
    ref = parity.reverse([book.index], parity.counts([book.index]), cells[1])[0]
    assert np.allclose(raw["chain"], ref)
    with pytest.raises(ValueError, match="original text"):
        finder.search(reader, b"pixels", method="joint_typed")
    with pytest.raises(ValueError, match="order"):
        finder.frames.check(reversed(book.identities))
    with pytest.raises(ValueError, match="encoder"):
        finder.frames.scores(np.zeros(2048, np.float32))
    with pytest.raises(ValueError, match="reader"):
        finder.search(Box(stamp="other"), "what", method="full")


def test_repeated_page_ties():
    _, reader, book, cells = make()
    repeated = Box(**vars(book))
    repeated.index = ix.Index.build([cells[1], cells[1], cells[1]])
    test = routes.Finder(shelf.Shelf([("A", repeated)]))
    result = test.search(reader, "a", method="chain")
    assert result.work["ties"] == 3 and result.entry()["page"] == 1
    assert check.blend([1, 2, 3], [2, 1, 3]) == [1, 2, 3]


def test_roles_and_question_proof():
    example = dict(
        doc_id="doc",
        question=" What is a nebula?  ",
        evidence_pages="[1]",
        answer="visible",
    )
    code, (q, gold) = reserve.eligible(example)
    assert (
        gold == 1
        and code == "ok"
        and q["ink"] == pages.identity(encode.picture(q["text"]))
    )
    assert reserve.eligible({**example, "question": "q" * 97})[0] == "long"
    assert reserve.eligible({**example, "evidence_pages": "[1,2]"})[0] == "multi"
    assert len(reserve.pick([example, example])[0][0][1]) == 1


def assignment(key=2, i=0):
    question = dict(text="example", ink="Q", row=i)
    group = dict(group=i, questions=[question], count=5)
    r = dict(
        group=i,
        row=i,
        query="Q",
        results={k: dict(order=[3, 2, 1, 5, 4]) for k in d.METHODS},
    )
    item = dict(index=key, valid=0 < key <= 5, group=i, row=i)
    return question, group, r, item


def test_all_modes_same_page(monkeypatch):
    q, group, r, item = assignment()
    plan = write.selection(q, group, r, item)
    assert plan["given"] == 2 and plan["displaced"] == 4
    assert set(write.selection(*assignment(key=0))) == set(d.METHODS)
    memory = io.BytesIO()
    hit = []

    def emit(app, volume, text, j, i, bank, selected):
        hit.append(j)
        return dict(page=j, source="same", record=dict(view="same", question="Q"))

    monkeypatch.setattr(write.desk, "emit", emit)
    monkeypatch.setattr(write.c, "cost", lambda _: dict(invocation="uuid"))
    write.collect(
        memory, None, Box(identities=["same"] * 5), group, {0: r}, {0: item}, {}, "rank"
    )
    assert len(hit) == 1
    with ZipFile(memory) as z:
        assert len(json.loads(z.read("records.json"))["cards"][0]["requested"]) == 9


def test_comparisons_document_weighted():
    assert score.grade("   ５kg ", "5kg", "stop", True)
    assert not score.grade("5kg.", "5kg", "stop", True)
    assert not score.grade("5kg", "5kg", "limit", True)
    rows = []
    for i in range(9):
        q, group, r, item = assignment(i % 4, i)
        x = write.selection(q, group, r, item)
        results = {
            k: score.measure(
                dict(reply=dict(text="X", valid=True, stop="stop")),
                1 if n == item["index"] else None,
                "x",
            )
            if (n := x.get(k))
            else score.measure(None, None, "x")
            for k in d.ALL
        }
        rows.append(dict(group=i // 2, answers=results))
    report = score.summary(rows)
    assert check.validate(rows, report) > 20
    assert report["documents"] == 5 and report["counts"]["given"]["joint"] == 6
    assert report["equal"]["given"]["joint"] == 0.6
    assert rank.routes.METHODS == d.METHODS
