"""Exercise all five glyph transfers through a real local browser."""

from equisymbol import reading
from equisymbol.visual_dialogue import layout
from research.reader_access import verify

pytest_plugins = ["test_visual_dialogue_session"]


def test_all_turns(caller, tmp_path, monkeypatch):
    caller.about = dict(source="Fixture", device="cpu", model="random")
    caller.detector = layout.detector()
    reader = reading.Reader(caller)
    monkeypatch.setattr(verify, "LIMIT", 2)
    p, q, _ = verify.CASES[0]
    expected = reader.read(q, page=p, limit=2).save(tmp_path / "direct")
    out = verify.visit(reader, tmp_path, expected)
    assert set(out["rows"]) == {"page", "letter", "before", "after", "original"}
    assert out["positions"] and out["actual_regions"]


def test_prefix_starts_together_but_prior_turn_is_reusable():
    from types import SimpleNamespace
    from equisymbol.page_room import JointFirstTurn

    calls = []

    def stream(page, *, reuse=True):
        calls.append((page, reuse))
        return SimpleNamespace(reuse=reuse)

    model = JointFirstTurn(SimpleNamespace(stream=stream))
    assert model.stream("new").reuse
    assert not model.stream("fresh", reuse=False).reuse
    assert calls == [("new", False), ("fresh", False)]
