"""Check the two-stage optical manifest chain even without workstation weights."""

from types import SimpleNamespace
import numpy as np
import pytest
from equisymbol.reading_on import quote


def test_navigation_restores_table_through_follow(monkeypatch, tmp_path):
    pins = {
        "recount": quote.checkpoint.AUDIT,
        "result": "score",
        "roster": "ink",
        "seal": "frozen",
        "preflight": "original",
        "follow": "terminal",
    }
    basis = [("roster", "tiles"), ("roster", "columns"), ("preflight", "additional")]
    assets = {
        name: {part + ".npy": part for key, part in basis if key == name}
        for name in ["roster", "preflight"]
    }
    (tmp_path / "reading-on").mkdir()
    for i, (_, k) in enumerate(basis):
        np.save(tmp_path / "reading-on" / (k + ".npy"), np.array([i]))
    manifests = {
        "recount": dict(matched=True, result="score"),
        "result": dict(seal="frozen", parameters={"follow": {"n": 5}}),
        "seal": dict(fits={"follow": "terminal"}, roster="ink"),
        "follow": dict(
            preflight="original",
            roster="ink",
            examples=4,
            decisions=6,
            parameters={"n": 5},
        ),
        "roster": dict(schedule=2, files=assets["roster"]),
        "preflight": dict(decisions=3, roster="ink", files=assets["preflight"]),
    }

    def get(name, k, pin):
        assert name == "reading-on" and pin == pins[k]
        return manifests[k]

    checked = []

    def check(file, pin):
        assert file.stem == pin
        checked.append(pin)
        return file

    desk = SimpleNamespace(reader=SimpleNamespace(model=1), stamp={"ok": True})
    monkeypatch.setattr(quote, "verified", get)
    monkeypatch.setattr(quote.cv, "digest", check)
    monkeypatch.setattr(quote.leaf, "restore", lambda *a, **kw: desk)
    monkeypatch.setattr(
        quote.cv.Room, "make", lambda model, *a: tuple(x.item() for x in a)
    )
    result, stamp = quote.room_for_training_state(tmp_path)
    assert checked == ["tiles", "columns", "additional"] and stamp == desk.stamp
    assert result.room == (0, 1, 2)
    manifests["preflight"]["roster"] = "different"
    with pytest.raises(ValueError, match="Unknown base"):
        quote.room_for_training_state(tmp_path)


def test_combined_reader_keeps_its_original_size_and_identity():
    reader = dict(eye="glyphs", reader="joint", coefficients=85836590)
    full = dict(
        **reader,
        writing_audit=quote.checkpoint.AUDIT,
        writing="follow",
        reader_coefficients=reader["coefficients"],
    )
    full["coefficients"] += 3
    base = SimpleNamespace(
        stamp=full,
        desk=SimpleNamespace(stamp=reader),
        writer=SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 3)]),
    )
    writer = SimpleNamespace(base=base)
    assert quote.writing_origin(writer) is reader
    for field, value in [
        ("coefficients", 85836590),
        ("reader_coefficients", 85836593),
        ("writing", "jump"),
        ("reader", "alien"),
        ("eye", "other"),
        ("writing_audit", ""),
    ]:
        base.stamp = dict(full)
        base.stamp[field] = value
        with pytest.raises(ValueError, match="Unknown visual writing"):
            quote.writing_origin(writer)
