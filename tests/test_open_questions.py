"""Use synthetic answer aliases, original glyph packets and a tiny local transformer."""

import threading
from types import SimpleNamespace as S

import pytest
from PIL import Image, ImageDraw
import torch

from equisymbol import language
from equisymbol.document_eye import symbol_question as model, conversation
from equisymbol.visual_dialogue import reading
from research.open_questions import emit, questions, grade, check, study as s
import test_reading_replay as fixtures

desk, loaded, stopped = fixtures.desk, fixtures.loaded, fixtures.stopped


def test_alias_boundaries_and_closed_answers():
    labels = [dict(text="18", aliases=["北京", "Québec City", "New York", "中国香港"])]
    for text, occur, whole in [
        ("１８１", 0, 0),
        ("18", 1, 1),
        ("中国香港", 1, 1),
        ("北京城", 1, 0),
        ("New Yorker", 0, 0),
        ("南北京", 1, 0),
        ("que\u0301bec city", 1, 1),
        ("『』", 0, 0),
    ]:
        names = grade.accepted(labels)
        g = grade.match(text, True, names)
        assert (g["occurrence"], g["whole"]) == (occur, whole)
        assert (len(names), occur, whole, g["f1"]) == check.independently(text, labels)
        assert grade.match(text, False, names) == dict(occurrence=0, whole=0, f1=0.0)
    assert (
        grade.match("one one two", True, grade.accepted([dict(text="one two two")]))[
            "f1"
        ]
        == 2 / 3
    )
    assert not grade.accepted([dict(text=None, aliases=None)])


def test_triplet_quality_clustering_and_unavailable():
    corpus = [
        dict(
            example_id=i,
            queries=dict.fromkeys(s.LANGS, "Question"),
            answers=dict.fromkeys(s.LANGS, [dict(text="Name", type="entity")]),
        )
        for i in range(5)
    ]
    counts, selected = questions.project(reversed(corpus))
    assert counts["eligible"] == len(selected) == len(corpus)
    req = []
    answers = []
    for i, d in enumerate(selected):
        for j, lang in enumerate(s.LANGS):
            order = list(s.ARMS[(3 * i + j) % 4 :] + s.ARMS[: (3 * i + j) % 4])
            req.append(
                dict(
                    ordinal=3 * i + j,
                    group=i,
                    lang=lang,
                    id=d["id"],
                    question="Question",
                    category=d["category"],
                    arm_order=order,
                )
            )
            for arm in order:
                unavailable = i == 4 and arm == "photograph"
                answers.append(
                    dict(
                        ordinal=3 * i + j,
                        group=i,
                        lang=lang,
                        arm=arm,
                        route=arm,
                        suggestion="question" if arm == "combined" else None,
                        text=None
                        if unavailable
                        else "Name"
                        if (i < 3 or arm == "combined")
                        else "Other",
                        valid=not unavailable,
                        failed=unavailable,
                        steps=1,
                        chars=2,
                        positions=3,
                        seconds=2.0 if arm == "symbols" else 3.0,
                        stop="error" if unavailable else "stop",
                    )
                )
    scores = list(grade.score(req, answers, corpus))
    d = grade.analyse(scores, 5)
    assert d["joint"]["symbols"]["whole"] == [2, 0, 0, 3] and d["word_equivalent"] == 15
    assert (
        d["decision"]["symbols"]["eligible"]
        and not d["decision"]["combined"]["eligible"]
    )
    assert (
        check.intervals(
            {k: [row for row in scores if row["arm"] == k] for k in s.ARMS},
            d["contrasts"],
            5,
        )["contrasts"]
        == 120
    )
    answers[3]["ordinal"] = 42
    with pytest.raises(AssertionError):
        list(grade.score(req, answers, corpus))


def network(desk):
    return S(
        writer=S(_writers=desk, see=language.see), lock=threading.RLock(), about={}
    )


@torch.inference_mode()
def test_symbols_from_grid(desk, stopped):
    net = network(desk)
    eye = model.Question(net)
    q = "Why?"
    item = eye.ask(q, symbols=False, limit=4)
    assert (
        conversation.replay(item.record, {k: item.files[k] for k in conversation.CORE})
        == 3
    )
    original = conversation.Conversation(net).ask(q, limit=4)
    assert original.record["answer"] == item.record["answer"]
    assert original.record["sha256"] == item.record["sha256"]
    assert emit.equivalents(net, q)["glyphs"] == item.record["question"]["fingerprint"]
    y = eye.ask(item.files["question.eqg"], symbols=True, limit=4)
    assert y.record["route"] == "symbols" and y.record["planes"] == []
    assert not reading.channel(reading.spelled("<|message|>")).lexical(
        desk.app._gate.base.proc.tokenizer
    )
    assert eye.ask("<|message|>", symbols=True, limit=4).record["route"] == "vision"


@torch.inference_mode()
def test_combined_preserves_entire_input(desk, stopped, monkeypatch):
    eye = model.Question(network(desk), camera=object())
    img = Image.new("RGB", (156, 48), "white")
    ImageDraw.Draw(img).text((5, 4), "Who built this?", fill="black")
    source = language.png(img)
    proposal = reading.channel(reading.spelled("Unknown"))
    monkeypatch.setattr(model, "tentative", lambda *_: proposal)
    a = eye.ask(source, symbols=False, limit=4)
    b = eye.ask(source, limit=4)
    assert b.record["route"] == "combined" and b.record["proposal"]["text"] == "Unknown"
    assert a.record["planes"] == b.record["planes"]
    assert b.files["question.png"] == a.files["question.png"]
    assert reading.opaque(b.files["proposal.eqg"]) == proposal.glyphs
    monkeypatch.setattr(model, "tentative", lambda *_: None)
    assert eye.ask(source, limit=4).record["sha256"] == a.record["sha256"]


@torch.inference_mode()
def test_reopen_saved_group_and_replay_every_stroke(desk, stopped, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile
    from research.open_questions import seal

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    net = network(desk)
    eye = model.Question(net, camera=object())
    img = Image.new("RGB", (156, 48), "white")
    ImageDraw.Draw(img).text((5, 4), "Where now?", fill="black")
    photo = language.png(img)
    tag = emit.c.digest(photo)
    monkeypatch.setattr(model, "tentative", lambda *_: reading.take("Where now?"))
    requests = [
        dict(
            ordinal=0,
            group=0,
            question="Where now?",
            lang="en",
            photo=tag,
            arm_order=list(s.ARMS),
        )
    ]
    pictures = BytesIO()
    with ZipFile(pictures, "w") as faces:
        faces.writestr(tag, photo)
    output = BytesIO()
    with ZipFile(pictures) as source:
        emit.issue(output, net, eye, source, requests, {})
    with ZipFile(output) as archive:
        group = emit.index(archive, {}, requests)
        (one,) = group["calls"]
        rows = [
            seal.verify_arm(archive, x, requests[0], one["digital"], photo)
            for x in one["observations"]
        ]
        assert [x["route"] for x in rows] == ["vision", "symbols", "vision", "combined"]
        assert rows[2]["planes"] == rows[3]["planes"]
        assert [x["steps"] for x in rows] == [3] * 4
        assert sum(a["parity"] for a in rows) == 2
