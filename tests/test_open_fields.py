"""No private book data or pretrained reader required."""

import json
from itertools import product
from types import SimpleNamespace as Obj
from io import BytesIO
from zipfile import ZipFile
import sqlite3

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from equisymbol.document_eye import field_accept as select, field_directory as d
from research.open_fields import check, reserve, emit, score, seal, study as h


def test_unique_and_missing():
    w = bytes([1, 2, 1, 2, 1])
    index = Obj(readings=[w, b""], fields=[Obj(tag=None), Obj(tag=None)])
    assert select.locate(index, w, "entry") == (0, "unique")
    assert select.locate(index, w, "date") == (None, "no_label")
    assert select.locate(index, bytes([1, 2, 3, 4, 5]), "entry") == (None, "absent")
    assert select.locate(index, w[1:], "entry") == (None, "length")
    assert select.locate(index, w * 4, "entry") == (None, "length")
    index.readings[1] = w
    assert select.locate(index, w, "entry") == (None, "ambiguous")
    with pytest.raises(ValueError):
        select.locate(index, b"aword", "entry")


def test_holdout_and_absence():
    pool = [
        dict(word=w, code=p, page=99)
        for w, p in [
            ("alpha", "16"),
            ("bravo", "16"),
            ("charlie", "17"),
            ("reserved", "12"),
        ]
    ]
    considered, n = reserve.take("ayto", pool, set(), {"reserved"})
    assert n == 1 and {r["code"] for r in considered} == {"16", "17"}
    assert not reserve.take("ayto", pool, {99}, set())[0]
    assert not reserve.take("ayto", pool, set(), {"reserved", "charlie"})[0]
    others = {"berry", "atoll", "orange", "cherry"}
    diff, bad, reason = reserve.negatives(
        "jin-root", "words", others, {"words", "berry"}
    )
    assert (
        diff == "atoll" and reason == "transposition" and sorted(bad) == sorted("words")
    )
    diff, bad, reason = reserve.negatives("ayto", "aaaaa", others, {"aaaaa"})
    assert len(diff) == 5 and reason == "substitution" and bad.count("a") == 4
    assert {"car", "colour", "carcolour"}.issubset(reserve.spellings("cár–Colour*"))


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(0.0))

    def word(self, x):
        logits = torch.full((len(x), d.CELLS, 27), -1e4)
        for n in range(d.CELLS):
            logits[:, n, n + 1 if n < 5 else 0] = 0
        return logits

    def date(self, x):
        z = torch.zeros((len(x), 2, 12))
        z[:, 0, 1] = 10
        z[:, 1, 6] = 10
        return z


def test_ink_and_replay():
    pic = Image.new("RGB", (768, 350), "white")
    draw = ImageDraw.Draw(pic)
    draw.text((10, 10), "abcde [16]", fill="black", font_size=29)
    model = Fake()
    inp = reserve.original.render("abcde", 0)
    wire = d.png(inp)
    assert d.png(d.eye.question(wire)) == wire
    placement = d.eye.Field(1, (8, 8, 99, 54), (103, 8, 170, 54), 0.7, 0.9)
    table = d.read(model, [np.full((32, d.eye.STRIP), 255, np.float32)]).astype("<f2")
    idx = d.Directory(
        "origin",
        "weights",
        [dict(size=list(pic.size), rgb=d.pages.identity(pic))],
        [placement],
        table,
        np.ones(1),
    )
    vol = Obj(title="Local", index=idx, render=lambda n: pic)
    desk = Obj(
        net=model, editions={"ayto": vol}, choice=dict(date=True), release=h.CHECK
    )
    record = dict(
        id=0,
        task="date",
        book="ayto",
        rgb=d.pages.identity(inp),
        picture=h.c.digest(wire),
    )
    outputs = []
    bank = BytesIO()
    with ZipFile(bank, "w") as data, ZipFile(BytesIO(), "w") as control:
        control.writestr(record["picture"] + ".png", wire)
        emit.run(desk, [record], control, data, outputs)
    receipt = json.loads(json.dumps(outputs))[0]
    count = seal.Counter()
    queue = seal.defaultdict(list)
    seal.contents(record, receipt, wire, model, vol, seal.labels(idx), queue, count)
    assert count["decisions"] == 3
    seen = set()
    with ZipFile(bank) as data:
        for place, r in queue["ayto", 1]:
            seal.packet(data, place, r, pic, seen, count)
            assert r["output"]["tag"]["text"] == "16"
        assert seen == set(data.namelist())
    assert count["packets"] == 3 and count["marks"] == 6


def test_component_scores_and_recount():
    rows = []
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE trial(book TEXT,task TEXT,face TEXT,method TEXT,g TEXT,p INTEGER,w INTEGER,reply INTEGER,ok INTEGER,verbatim INTEGER)"
        )
        for page, slot, g in product(range(13), range(2), h.GROUP):
            arms = {}
            for arm in h.METHOD:
                offer = g == "real" or arm != "unique"
                correct = g == "real" and page != 3
                valid = correct if g == "real" else not offer
                arms[arm] = dict(returned=offer, success=valid, exact=correct)
                db.execute(
                    "INSERT INTO trial VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        "ayto",
                        "date",
                        "normal",
                        arm,
                        g,
                        page,
                        slot,
                        offer,
                        valid,
                        correct,
                    ),
                )
            rows.append(
                dict(
                    page=page,
                    book="ayto",
                    task="date",
                    slot=slot,
                    group=g,
                    arms=arms,
                    seconds=dict.fromkeys(h.METHOD, 0.02),
                )
            )
        outcome = score.evaluate(rows)
        assert outcome["counts"]["unique"]["pairs_exact"] == 12
        assert outcome["counts"]["unique"]["real"]["success"] == 24
        assert not outcome["pass_all"] and not outcome["conditions"]["precision"]
        assert not check.check(db, ("ayto", "date", "normal"), outcome)
        outcome["paired"]["unique-edit"]["lower"] = 0
        with pytest.raises(AssertionError):
            check.check(db, ("ayto", "date", "normal"), outcome)


def test_location_requires_the_two_centres():
    candidate = dict(
        stop="complete",
        entry=dict(sheet=7, head=(0, 1, 60, 40), tag=(30, 30, 50, 42)),
        output=dict(tag=dict(text="16")),
        status="ready",
        reading="words",
    )
    key = dict(
        page=7,
        word="words",
        group="real",
        code="16",
        box=[0.1, 0.1, 0.6, 0.5],
        tag=[0.3, 0.3, 0.5, 0.5],
    )
    for target in [
        key,
        {**key, "page": 2},
        {**key, "box": [0.7, 0.7, 0.9, 0.9]},
        {**key, "code": "17"},
    ]:
        first = score.response(candidate, target, (100, 100), "date")
        second = check.decide("date", True, target, candidate, (100, 100))
        assert first == second and first["success"] == (target == key)
    key["tag"] = [0.1, 0.1, 0.4, 0.6]
    assert not score.response(candidate, key, (100, 100), "date")["success"]
