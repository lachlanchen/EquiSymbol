from types import SimpleNamespace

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
