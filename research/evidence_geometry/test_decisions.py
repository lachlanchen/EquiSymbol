"""Synthetic articles. Averages can hide a collapsed language, prompt or cost."""

from copy import deepcopy
import pytest
import torch

from equisymbol.geometry_system import reconstruct
from equisymbol.evidence_reader import EvidenceReader
from research.visual_phrases.test_deployment import pair, example
from . import analysis as a, emit, selection, reserve as r


def fixture(kind):
    row = example(kind)
    for v in r.VIEWS:
        for model, i in (("deep", 1), ("posterior", 0), ("forecast", 1), ("shifted", 0)):
            row["scores"][model + "-" + v] = pair(i, 1)
            row["scores"][model + "-" + v + "-erased"] = pair(0, 0)
    return row


def test_nomination_requires_both_controls_and_both_fonts():
    def nominate(items):
        stats = a.estimate(items, (*emit.release.ARMS, "bound"), fresh=False, repeats=75)
        return a.nominate(stats)

    rows = [fixture(k) for k in a.earlier.NAMES for _ in range(5)]
    v = nominate(rows)
    assert v["geometry_advantage"] and v["short"] == v["for_cost"] == "forecast"
    for row in rows:
        row["scores"]["shifted-serif"] = pair(1, 1)
    v = nominate(rows)
    assert not v["geometry_advantage"] and v["short"] == "posterior" and v["for_cost"] == "bound"
    for row in rows:
        for v in r.VIEWS:
            row["scores"]["posterior-" + v] = pair(1, 1)
    assert nominate(rows)["for_cost"] == "posterior"
    for row in rows:
        row["scores"]["posterior-serif-erased"] = pair(1, 1)
    assert nominate(rows)["for_cost"] == "bound"


def fresh_article(kind):
    row = fixture(kind)
    for v in r.VIEWS:
        for name in ("bound", "forecast", "qwen"):
            items = row["scores"][name + "-" + v]
            for item in items:
                t = 101 if name == "qwen" else 1
                item["timing"] = [
                    dict(
                        sweep=step,
                        identical=True,
                        physical=t,
                        ns=t,
                        exact=True,
                        spelling=True,
                        both_criteria=True,
                    )
                    for step in range(3)
                ]
    return row


def fresh_study():
    rows = [fresh_article(k) for k in r.NAMES for _ in range(16)]
    names = ("bound", "forecast")
    stats = a.estimate(rows, names, fresh=True, repeats=100)
    for k, doc in stats["collections"].items():
        if k in r.BILINGUAL:
            doc["n"] = 64
    clock = selection.pool(rows, names)
    return stats, clock


def decide(stats, clock, device="a"):
    model = dict(
        before=dict(boards=[dict(uuid=device)]),
        models={
            k: dict(energy=[], inventory=dict(total=n))
            for k, n in (("bound", 20519132), ("forecast", 16970204))
        },
    )
    baseline = dict(parameters=dict(learned=2127532032), energy=[dict(boards=[dict(uuid="a")])])
    return a.decision(stats, clock, "forecast", "forecast", model, baseline, allow=True)


def test_no_global_substitution_and_different_clocks():
    stats, timing = fresh_study()
    v = decide(stats, timing)
    assert v["bilingual"]["matched_typical"] and v["bilingual"]["retention"]
    assert not v["core"]["matched_pass"] and not v["propose_replacement"]
    assert not decide(stats, timing, "b")["bilingual"]["matched_typical"]
    assert timing["bilingual"]["forecast-serif"]["calls"] == 192
    timing["bilingual"]["qwen-serif"]["full"]["median_ms"] = 2e-5
    narrower = decide(stats, timing)["bilingual"]
    assert narrower["matched_size"] and narrower["matched_pass"] and not narrower["matched_typical"]
    timing["bilingual"]["forecast-sans"]["unchanged"] -= 1
    assert not decide(stats, timing)["bilingual"]["matched_pass"]


def test_no_average_hides_low_local_bound():
    stats, timing = fresh_study()
    local = stats["collections"]["zh-writing"]["rates"]
    local["vs-qwen-forecast-sans:spelling"]["interval"][0] = -0.031
    assert not decide(stats, timing)["bilingual"]["matched_size"]
    local["vs-qwen-forecast-sans:spelling"]["interval"][0] = -0.03
    assert decide(stats, timing)["bilingual"]["matched_size"]
    stats["macro"]["bilingual"]["sensitivity-qwen-serif:exact"]["interval"][0] = 0
    assert not decide(stats, timing)["bilingual"]["matched_pass"]


def test_unweighted_per_collection():
    rows = [fixture(k) for i, k in enumerate(r.NAMES) for _ in range(2 + i)]
    for row in rows:
        if row["key"] == "en-reddit":
            row["scores"]["forecast-serif"] = pair(0, 0)
    v = a.estimate(rows, ("bound", "forecast"), fresh=True, repeats=100)
    assert v["macro"]["bilingual"]["forecast-serif:exact"]["value"] == 0.5
    assert v["macro"]["core"]["forecast-serif:exact:pair"]["value"] == 2 / 3


@pytest.mark.parametrize("layers", [4, 12])
def test_only_complete_deployment(layers):
    source = EvidenceReader(43, depth=layers)
    params = source.state_dict()
    actual = reconstruct(43, params)
    assert not actual.training and all(not t.requires_grad for t in actual.parameters())
    assert len(actual.layers) == layers and not len(actual.extra)
    mutated = deepcopy(params)
    mutated["extra.0.weight"] = torch.ones(1)
    with pytest.raises(ValueError):
        reconstruct(43, mutated)
    partial = {k: v for k, v in params.items() if not k.startswith("layers.2.")}
    with pytest.raises(ValueError):
        reconstruct(43, partial)
    params[next(k for k, t in params.items() if t.is_floating_point())].fill_(float("nan"))
    with pytest.raises(ValueError):
        reconstruct(43, params)
