from types import SimpleNamespace

import numpy as np
import pytest

from research import emit_stream_crop_readings as run


def test_prompt_receipt(monkeypatch):
    speech = run.flow.old.inputs.parallel
    monkeypatch.setattr(speech, "reading", lambda v, q, lang: v + q)
    monkeypatch.setattr(
        speech,
        "chat_ids",
        lambda value, codec, system, cap: (list(value.encode()), int(len(value) > 20)),
    )
    key = dict(key=7, style="clean", photo="id")
    a = dict(kind="article", **key, versions=dict(cuts="一页", tone="一页"))
    m = dict(**key, questions=["什么？", "哪一页？"], lang="zh")
    req, pool = run.questions([a], [m], object())
    assert len(req) == 4 and len(pool["read"]) == 2
    assert [r["arm"] for r in req] == ["clean-cuts"] * 2 + ["clean-tone"] * 2
    assert all(r["answer"] == run.flow.identity(pool["read"][r["answer"]]) for r in req)
    with pytest.raises(AssertionError):
        run.questions([a], [dict(m, photo="other")], object())


@pytest.mark.parametrize("reason", ["No image", "Empty"])
def test_failed_print_stays_in_roster(reason):
    class Camera:
        def read(self, photo, *, method):
            if reason == "No image":
                raise ValueError("No image")
            return SimpleNamespace(view=SimpleNamespace(text=""), folio=()), None

    row = dict(photo=run.sha256(b"file").hexdigest(), error=None)
    archive = SimpleNamespace(read=lambda k: b"file")
    assert run.intake(Camera(), archive, row, None) is None
    assert row["error"]
    with pytest.raises(AssertionError):
        run.intake(Camera(), archive, dict(photo="wrong"), None)


def test_document_order_and_gate():
    from research import grade_stream_crop_readings as grade

    fake = {}
    for reader, saving in [("field", 0), ("line", 0.15), ("tone", 0.1), ("cuts", 0.1)]:
        fake[reader] = np.asarray([0.2 - saving, 0.1 - saving, 0.1 - saving])
    compared = grade.contrast(fake, lower=True)
    assert compared["tone_vs_field"]["limits"][0] > 0 and compared["tone_vs_cuts"]["limits"] == [
        0.0,
        0.0,
    ]
    docs = {
        "additional": {
            "paired": {
                "readers": {k: {"edits": v} for k, v in {"field": 14, "cuts": 7, "tone": 6}.items()},
                "saved": compared,
            }
        }
    }
    deck = {a: dict(correct=200 - (a != "field"), n=200) for a in run.READERS}
    assert grade.decide(docs, {}, deck)["permitted"] == "cuts"
    deck["cuts"]["correct"] = 198
    decision = grade.decide(docs, {}, deck)
    assert decision["permitted"] == "tone" and decision["continuous"] == "line"
    deck["tone"]["correct"] = 198
    assert grade.decide(docs, {}, deck)["permitted"] is None


def test_only_true_spaces_change():
    from research import grade_stream_crop_readings as grade

    assert grade.spacing("a b", "a\tb") == dict(space_error=1, space_added=0)
    assert grade.spacing("甲乙", "甲 乙") == dict(space_error=0, space_added=1)


def test_recount_by_document():
    from research import grade_stream_crop_readings as grade, check_stream_crop_readings as check

    before = {k: np.arange(96, dtype=float) / 100 for k in check.METHODS}
    before["cuts"] = 1 - before["field"]
    before["tone"] = np.round(before["line"])
    drift = []
    result = grade.contrast(before, lower=True)
    assert check.compare(result, before, drift, lower=True) == 5
    assert max(drift) < 1e-12
    result["tone_vs_line"]["limits"][0] += 0.01
    with pytest.raises(AssertionError):
        check.compare(result, before, drift, lower=True)
