"""Boundary fixtures for uncertain signs, local examples and article replies."""

from __future__ import annotations

import json
from threading import RLock
from types import SimpleNamespace as NS
import zlib
import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from radial.stream_codec import V, END
from radial.stream_desk import Desk, b64, mark
from radial.stream_drawing_book import Book
from radial.stream_drawing_desk import Link, consult
from radial.stream_drawing_dialogue import Library, export
from radial.stream_example_bank import Learner, one, observe
from radial.stream_folio import Folio, png
from radial.stream_illustrated_writer import Turn
from radial.stream_local_words import realize
from radial.stream_mixed_writer import Step
from radial.stream_open_sign import pack
from radial.stream_sign_readings import native


class Fixture(torch.nn.Module):
    def see(self, tile):
        grid = torch.as_tensor(tile).float().reshape(8, 6, 8, 6).mean((1, 3)).reshape(1, 64)
        key = torch.nn.functional.pad(grid, (0, 64))
        return torch.nn.functional.normalize(key), torch.tensor([[12.0] + [0.0] * 8])


def image(n):
    im = Image.new("RGBA", (53, 46), (21, 70, 52, 0))
    d = ImageDraw.Draw(im)
    d.line([(8, 3), (44, 40) if n else (8, 40), (44, 3)], fill="#080E1C", width=5)
    return png(im)


@pytest.fixture(scope="module")
def agent():
    joint = native()
    return NS(joint=joint, model=NS(shelf=NS(tiles=None)), guard=RLock())


def desk(agent, cut=0.6):
    eye = Fixture().eval()
    src = [observe(eye, image(j)).feature for j in (0, 1)]
    docs = [
        zlib.compress(json.dumps(dict(head=name, sections=[], pictures=[], group="fixture")).encode())
        for name in ("A", "B")
    ]
    book = Book(eye, pack(np.stack(src)).tobytes(), cut, docs)
    reader = Learner(eye, "a0" * 32, 0.66)

    def generate(bound, bank, budget, inputs, surface, *, edit, notify):
        acts = (V, END)
        result = realize(agent.joint, bank, acts)
        events = tuple(Step(j, i, -1, 0.9, (), (1.0,)) for j, i in enumerate(acts))
        if notify:
            notify(events[0], bank.cells[0])
        return Turn(result, bound.prompt, events, inputs, bank, bound.positions, surface)

    writer = NS(agent=agent, network=NS(cfg=NS(context=1024)), generate=generate)
    d = Desk(agent, {}, books=False)
    d.signs = Link("demo", book, reader, {"reference": Library(book, writer)})
    return d


def test_examples_are_portable_and_local_to_request(agent):
    d = desk(agent)

    def compare(**opts):
        got = []
        d.handle(dict(op="example-bank", **opts), got.append)
        assert len(got) == 1
        return got[0]

    a, b = [dict(image=b64(image(i))) for i in (0, 1)]
    x = compare(examples=[a, a], query=b)
    assert x["slots"] == (2,) and x["result"]["reason"] == "single_option"
    assert x["source"]["eqg"] == x["answer"]["eqg"]
    y = compare(bank=x["bank"], examples=[b], query=dict(eqg=x["answer"]["eqg"]))
    assert y["slots"] == (2, 1) and y["bytes"] == 96
    assert y["result"]["accepted"] and y["result"]["winner"]["slot"] == 1
    z = compare(bank=y["bank"], keep=[1, 0], query=a)
    assert z["result"]["winner"]["slot"] == 1
    assert z["answer"]["items"][0]["text"] is None
    assert compare(bank=y["bank"], keep=[0])["bank"] == x["bank"]
    with pytest.raises(ValueError):
        compare(query=a)
    with pytest.raises(ValueError):
        compare(examples=[dict(text="A")])
    with pytest.raises(ValueError):
        compare(examples=[a], head="dishonest")
    with pytest.raises(ValueError):
        compare(bank=y["bank"], query=dict(eqg=y["sample"]["eqg"]))
    with pytest.raises(ValueError):
        compare(bank=y["bank"], keep=[False])


def test_untouched_image_on_refusal(agent, tmp_path):
    d = desk(agent, 1.0)
    lib = d.signs.readers["reference"]
    r = lib.answer(image(0), "What is this?")
    assert r.status == "low_confidence" and r.turn is None
    assert r.visual.cells[0] == one(image(0))
    r2 = export(r, agent.joint, tmp_path / "result")
    assert not r2["found"] and r2["raw"] is None and not r2["addresses"]
    assert (tmp_path / "result/answer.eqg").read_bytes() == (tmp_path / "result/query.eqg").read_bytes()


def test_question_receives_image_not_substitute_text(agent, monkeypatch, tmp_path):
    d = desk(agent)
    joint = agent.joint
    lib = d.signs.readers["reference"]

    def see(raw, asked, *, history):
        # The two optical readings are deliberately wrong. Neither can set the article.
        seen = NS(folio=joint.alphabet.spelling.render(b"z"), kind="camera")
        q = NS(folio=joint.alphabet.spelling.render(asked.encode()))
        return NS(seen=seen, question=q, history=tuple(history))

    monkeypatch.setattr(agent, "see", see, raising=False)
    for i in (0, 1):
        raw = image(i)
        events = []
        obj = dict(
            op="generate",
            route="reference",
            input=dict(image=b64(raw)),
            question=dict(text="Which one?"),
        )
        d.handle(obj, events.append)
        assert [r["event"] for r in events] == ["surface", "illustration", "result"]
        trial = events[0]["data"]
        assert trial["items"][0]["text"] is None and trial["items"][0]["digest"] == one(raw).digest
        answer = events[2]
        assert answer["trace"]["key"] == "AB"[i]
        assert answer["trace"]["addresses"] == [0] and answer["choice"] == "reference"
        src = mark(agent, {"eqg": trial["eqg"]})
        reply = lib.answer(joint.read(src).cells, "Which one?")
        assert reply.visual.cells[0].digest == answer["output"]["items"][0]["digest"]
        files = export(reply, joint, tmp_path / str(i))["files"]
        assert "figure-001.png" in files and "article.eqg" in files
        q = see(raw, "Why?", history=[])
        assert consult(d, obj, src, q)[1].page.head == "AB"[i]
        q.seen.folio = joint.alphabet.spelling.render(b"xx")
        assert consult(d, obj, raw, q) is None
        assert consult(d, obj, joint.alphabet.spelling.render(b"z"), q) is None
        assert consult(d, obj, Folio((one(raw), one(raw))), q) is None
        assert consult(d, obj, "single", q) is None


def test_keep_unlisted_is_a_separate_decision(agent):
    from dataclasses import replace
    from radial.stream_absent_sign import Keep

    d = desk(agent)

    def send(**kw):
        cards = []
        d.handle(dict(op="example-bank", **kw), cards.append)
        return cards[0]

    clips = [dict(image=b64(image(i))) for i in (0, 1)]
    first = send(examples=[clips[0]])
    bank = send(bank=first["bank"], examples=[clips[1]])
    same = dict(bank=bank["bank"], query=clips[1])
    with pytest.raises(ValueError):
        send(**same, may_be_missing=True)
    d.signs = replace(d.signs, refusal=Keep(2, 0.99))
    assert d.signs.about()["refusal"]
    chosen = send(**same)
    assert chosen["result"]["accepted"] and chosen["law"] is None
    blocked = send(**same, may_be_missing=True)
    assert blocked["result"]["reason"] == "preserved"
    assert blocked["answer"] == blocked["source"]
    assert blocked["law"]["absent"] > 0.9
    assert blocked["bank"] == bank["bank"]
    with pytest.raises(ValueError):
        send(**same, may_be_missing="true")
