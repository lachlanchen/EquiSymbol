"""Synthetic bilingual rosters and score tables. No release or held data."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from research.glyph_law import source as s, source_scores as sc, source_recount as verify
from equisymbol import drawing as d


def cases():
    labels = np.full(128, -1, dtype=int)
    labels[97:101] = [0, 1, 2, 0]  # a and d have the same physical stamp.
    inverse = np.array([-1, 98, 99])
    q = []
    refs = []
    for c in s.CORPORA:
        for j in range(10 if c == "opus" else 12):
            key = c + str(j)
            for lang in ("en", "zh"):
                rid = key + lang
                flags = {2: "a水", 4: "", 5: "a" * 192}
                target = flags.get(j, "cd") if lang == "en" else "ab"
                q.append(dict(id=rid, prompt="db"))
                refs.append(dict(id=rid, corpus=c, key=key, direction=lang, answer=target))
    return q, refs, labels, inverse


def test_admission():
    q, refs, labels, inv = cases()
    units, counts = s.roster(q, refs, labels, inv)
    assert [counts[c]["units"] for c in s.CORPORA] == [3, 4]
    for c in s.CORPORA:
        assert counts[c]["en_empty"] == counts[c]["en_missing"] == counts[c]["en_oversize"] == 1
        assert counts[c]["singleton"] == 1 and counts[c]["excluded"] == 3
        target = units[c, "en"][0]["targets"][0]
        assert target["outside"] == [1, 0] and target["aliases"] == [0, 1]
        assert target["program"] == [2, 0]
        assert units[c, "zh"][1]["targets"][0]["id"] == c + "3zh"
        assert units[c, "zh"][1]["targets"][1]["id"] == c + "6zh"
    with pytest.raises(ValueError):
        s.roster(q[:-1], refs, labels, inv)


def test_full_paired_recount():
    blocks, _ = s.roster(*cases())
    data = {}
    rows = {}
    rng = np.random.default_rng(880)
    for k, units in blocks.items():
        data[k] = {}
        rows[k] = {}
        for a in s.ARMS:
            data[k][a] = []
            rows[k][a] = []
            for u in units:
                vals = [
                    dict(action=rng.random(3).tolist(), ink=rng.random(2).tolist()) for _ in range(4)
                ]
                data[k][a].append(sc.costs(vals, u))
                rows[k][a].append(verify.measure(u, vals))
    details = {
        c + "_" + lang: {a: sc.summary(v) for a, v in series.items()}
        for (c, lang), series in data.items()
    }
    result = dict(groups=details, **sc.comparison(data))
    report = verify.rebuild(rows, result)
    assert report["max_absolute_error"] < 1e-12 and report["intervals"] == 90
    result["macro"]["contrasts"]["ahead_minus_displaced"]["loss"]["upper"] += 0.01
    with pytest.raises(AssertionError):
        verify.rebuild(rows, result)


def test_first_mark_offsets_and_tie():
    unit = dict(targets=[dict(program=[1], outside=[1], aliases=[0])] * 2)
    rows = [dict(action=[1, 2], ink=[n]) for n in [0, 4, 3, 7]]
    assert sc.costs(rows, unit)["tie"] == 1
    rows[2]["ink"] = [3.00009]
    assert sc.costs(rows, unit)["tie"] == 1
    rows[2]["ink"] = [4]
    values = sc.costs(rows, unit)
    assert values["gain"] == 0.25 and values["correct"] == 1
    stats = sc.summary([values])
    assert stats["outside_ink_gain"] == stats["first_ink_gain"] == 0.5
    assert stats["stop_gain"] == 0 and stats["ink_contribution"] == 0.25


@torch.inference_mode()
def test_actual_program_execution(monkeypatch):
    blocks, _ = s.roster(*cases())
    torch.manual_seed(334)
    cfg = d.motor.Configuration(
        page=d.motor.Page(channels=12, heads=2, hidden=56, depth=1, groups=10),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=12,
        distance=8,
    )
    marks = torch.randint(256, (523, 256), dtype=torch.uint8)
    model = d.motor.Writer(cfg, canvas=d.shapes.Shared(marks)).eval()
    monkeypatch.setattr(s.emit.external, "page", lambda q: SimpleNamespace(page=q["id"]))

    def observe(camera, inputs, device):
        return d.native.View(
            torch.rand(len(inputs), 8, 384), torch.zeros(len(inputs), 8, dtype=torch.long)
        )

    monkeypatch.setattr(d.native, "observe", observe)
    tests = []
    final = list(s.evaluate(SimpleNamespace(model=model, camera=None), cases()[0], blocks, tests))
    assert len(tests) == 4 and len(final) == 14
    for i in tests:
        assert i["prefix_drift"] < 1e-6 and i["bits"] < 1e-4
    assert len(final[0]["costs"]) == 4 and len(final[0]["costs"][0]["ink"]) == 2
