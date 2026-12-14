"""Synthetic checks only. Do not open a single held reference or weight."""

from dataclasses import replace
import numpy as np
import pytest
import torch

from radial.stream_glance_reader import Reader, Selector
from radial.stream_folio import Glyph, Folio
from radial.stream_unlabelled_reader import Input
from research import (
    reserve_stream_glance as extra,
    emit_stream_glance as report,
    grade_stream_glance as assess,
)


def fields():
    rng = np.random.default_rng(751)
    return tuple(Glyph(11 + i, 21, rng.bytes((11 + i) * 21 * 4)) for i in range(10))


def test_indexed_palette_and_exact_bytes(tmp_path):
    typ = extra.Palette()
    a, b = fields()[:2]
    x = Folio((a, b, replace(a, text="Y")))
    assert typ.add(x) == [0, 1, 0]
    tmp = tmp_path / "ink.zip"
    typ.export(tmp)
    with report.ZipFile(tmp) as z:
        recover = extra.restore(z)
    assert recover == [a, b]
    v = report.serialize(x)
    assert assess.picture(v) == x.strip_labels()
    for damaged in [v[:-1], v + b"a"]:
        with pytest.raises(ValueError):
            assess.picture(damaged)


def test_homographs():
    engine = extra.Shaper()
    q = engine("red, RED, Red")
    key = dict(offset=[0, 3], answers=["red", "RED", "Red"])
    answers = extra.boundaries(q, key)
    assert len(answers) == 3 and all(len(v) == 1 for v in answers.values())
    p = engine("X" + "a" * 101 + "Z")
    assert extra.boundaries(p, dict(offset=[1, 102], answers=["a" * 101])) is None


def test_empty_guard(tmp_path, monkeypatch):
    f = tmp_path / "trial.json"
    f.write_bytes(b"{}")
    monkeypatch.setattr(extra, "REPORT", f)
    with pytest.raises(ValueError):
        list(extra.read_source(""))
    with pytest.raises(ValueError):
        report.authenticated("")


def test_costs_and_complete_output(tmp_path, monkeypatch):
    torch.manual_seed(17)
    glyphs = fields()
    q, p = Folio(glyphs[:2]), Folio(glyphs[2:])

    def source(section, joint):
        for j in range(3):
            a = Folio((glyphs[0],)) if j == 2 else q
            b = Folio((glyphs[1],)) if j == 0 else p
            if section == "transfer" and j == 2:
                b = Folio((glyphs[2],) * 960)
            yield (
                dict(
                    index=j,
                    uid=str(j),
                    section=section,
                    view="pictures"
                    if section == "transfer"
                    else "typed"
                    if j == 1 and section == "primary"
                    else "mixed",
                    q_pixels=a.fingerprint,
                    p_pixels=b.fingerprint,
                    sizes=[len(a), len(b)],
                ),
                a,
                b,
            )

    readers = {a: Reader(Selector(a).eval().requires_grad_(False), compiled=False) for a in report.ARMS}

    class Large:
        def observe(self, pairs):
            a = readers["shift"].observe(pairs)
            return Input(a.page, torch.nn.functional.pad(a.bank, (128, 0)))

        def choose(self, pairs, state, record):
            def bridge(v, scores):
                record(state, scores)

            return readers["shift"].choose(pairs, Input(state.page, state.bank[:, 128:]), record=bridge)

    monkeypatch.setattr(report, "roster", source)
    monkeypatch.setattr(report, "NEW", tmp_path)
    output = report.capture(readers, Large(), None, tmp_path)
    assert output["counts"]["actions"] == 5 * 4 + 3 * 10 + 3 * 8 + 2 * 4
    records = list(report.load_rows(tmp_path / "answers.jsonl.gz", output["files"]["answers.jsonl.gz"]))
    batches, c = assess.verify(records, output, None)
    assert c["drift"] < 1.0e-5 and not records[-1]["arms"]
    for r in batches["new"]:
        assert r["arms"]["pages"]["edges"] == r["arms"]["shift"]["edges"]
    records[0]["arms"]["shift"]["left"] += 1
    with pytest.raises(AssertionError):
        assess.verify(records, output, None)


def test_stats_complete_article():
    rows = []
    for article in range(20):
        for slot in range(2):
            yes = dict(exact=True, sha256="Y")
            no = dict(exact=False, sha256="n")
            row = dict(
                slot=slot,
                doc=article,
                arms={"pages": yes if slot == 1 else no, "shift": yes, "shift-erased": no},
            )
            rows.append(row)
    r = assess.summarize(rows, 2, reps=100)
    assert r["articles"] == 20 and r["scores"]["pages"]["both"] == 0
    compare = r["comparisons"]["shift/pages"]
    assert compare["single"] == dict(gained=20, lost=0, lower=0.5, upper=0.5, change=0.5)
    assert compare["paired"] == dict(gained=20, lost=0, lower=1, upper=1, change=1)
    other = assess.summarize([r for r in rows if not r["slot"]], 1, reps=100)
    assert other["comparisons"]["shift/pages"]["paired"] is None
    with pytest.raises(AssertionError):
        assess.summarize(rows[::-1], 2, reps=1)
