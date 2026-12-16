"""Verify that the experimental client checks what it actually timed."""

from types import SimpleNamespace
import pytest
import torch

from radial.stream_folio import Folio
from research.open_page import compare as c
from test_open_page import reader as reader, make_image


@torch.inference_mode()
def test_turns(reader, monkeypatch):  # noqa: F811 - shared pytest fixture
    import equisymbol.uncertain_page as u

    monkeypatch.setattr(u, "lexicon", lambda: SimpleNamespace(known=lambda _: None))
    questions = [Folio(reader.register[2:5]), Folio(reader.register[3:7])]
    raw = make_image()
    original = [c.pack(c.one(reader, raw, q)) for q in questions]
    assert all(r["error"] is None for r in original)
    assert all(k in original[0] for k in ("evidence", "visual", "spelling", "scan", "score"))
    item = dict(turns=list(zip(questions, original, strict=True)))
    for t in c.TASKS:
        for sequence in ((1, 0), (0, 1)):
            record = c.pair(reader, t, -2, item, raw, 7, "clean", sequence)
            assert [v["slot"] for v in record["turns"]] == list(sequence)
            assert all(v["identical"] and v["score_equal"] for v in record["turns"])
    opened = c.Reading(reader)
    c.one(opened, raw, questions[0])
    with pytest.raises(ValueError, match="same encoded page"):
        c.one(opened, raw + b"extra", questions[1])
    for field in ("scan", "evidence", "visual", "right", "left", "holes", "spelling", "reason"):
        damaged = original[1].copy()
        damaged[field] = "altered"
        assert not c.compare(damaged, original[1])["identical"]


def test_every_question_counts():
    rows = []
    for t in c.TASKS:
        for j in range(-2 if t == "retained" else 0, 3):
            for _ in range(64):
                for view in c.reserve.VIEWS:
                    rows.append(
                        dict(
                            task=t,
                            sweep=j,
                            view=view,
                            opening=5,
                            turns=[
                                dict(
                                    ns=9 if t == "retained" else 12,
                                    physical=6,
                                    failed=False,
                                    identical=True,
                                    score_equal=True,
                                    score_error=0,
                                )
                                for _ in range(2)
                            ],
                            storage=dict(features=4),
                        )
                    )
    assert c.summary(rows)["qualified"]
    rows[-1]["turns"][0]["score_equal"] = False
    assert not c.summary(rows)["qualified"]
