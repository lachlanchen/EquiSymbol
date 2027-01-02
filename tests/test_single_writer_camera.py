"""Reading-plane equality is stricter than the downstream model input."""

from types import SimpleNamespace
from research.single_writer import camera as audit
import pytest


@pytest.mark.parametrize(
    ("cell", "mapped", "letter"),
    [(True, True, True), (True, False, True), (False, False, False)],
)
def test_divergence(monkeypatch, cell, mapped, letter):
    expected = dict(
        packet="a", status="ready", marks=[65], runs=[26], edits=0, letters=1
    )
    changed = dict(
        expected,
        packet="b",
        marks=[65 if letter else 67],
        runs=[26 if mapped else 27],
        edits=int(not letter),
    )
    entries = [(expected, ("xy", "y")), (changed, ("xy", "y" if cell else "z"))]
    monkeypatch.setattr(audit, "result", lambda *args: entries.pop(0))
    record = audit.compare(
        None, None, None, SimpleNamespace(), dict(typed=expected, picture=expected)
    )
    row = audit.summary([record])
    assert row["letters"] == 1 and row["paired"] == 0 and row["captured"] == 1
    assert bool(row["proposal"]) == cell and bool(row["runs"]) == mapped
    assert row["base"]["exact"] == 1 and bool(row["application"]["exact"]) == letter


def test_failure_never_counts_as_matching(monkeypatch):
    bad = dict(packet=None, status="unread", marks=[], runs=[], edits=1, letters=1)
    monkeypatch.setattr(audit, "result", lambda *args: (bad, (None, None)))
    record = audit.compare(
        None, None, None, None, dict(typed=dict(marks=[65], edits=0), picture=bad)
    )
    assert not any(
        record[k] for k in ("both", "runs", "captured", "proposal", "paired")
    )
    assert not record["application"]["exact"]
