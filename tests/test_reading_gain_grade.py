"""Test display-name recovery with real published scores, without model calls."""

import copy
from pathlib import Path
import json
import pytest
from research.reading_gain import grade, recount, seal, write
from research.ink_transport import grade as predecessor
from research.ink_prediction import emit


def roundtrip(table):
    # Supply the previously scored Odds results under the trial condition's
    # slot in this test only, including every historical control.
    slots = recount.slab(table, ("original", "ink", "state", "odds"))
    renamed = predecessor.remap(
        slots, dict(zip(recount.independent.NAMES, grade.ORDER, strict=True))
    )
    grade.validate(renamed, table)
    assert recount.slab(renamed, grade.ORDER) == slots
    for label in ("metrics", "paired"):
        bad = copy.deepcopy(renamed)
        bad[label][next(k for k in bad[label] if "gain" not in k)] = {}
        with pytest.raises(ValueError):
            grade.validate(bad, table)
    return renamed


def test_all_historical_overlaps():
    old = json.loads(Path("evidence/stream-v1/ink-transport/result.json").read_text())
    statistic = roundtrip(old["transfer"])
    panels = {k: roundtrip(v) for k, v in old["retention"].items()}
    audit = dict(transfer=statistic, retention=panels)
    status = grade.decisions(audit, 148)
    fit = dict(trainable=81920, ratio=148)
    recount.check_rule(audit | dict(decision=status), fit)
    assert not status["substitute"]
    assert not status["improves"]
    altered = dict(status, substitute=True)
    with pytest.raises(ArithmeticError):
        recount.check_rule(audit | dict(decision=altered), fit)
    for panel in (
        statistic,
        panels["reading"],
        panels["book"],
        panels["wmt22/en-zh"],
        panels["wmt22/zh-en"],
    ):
        for name, y in panel["paired"].items():
            if name.startswith("gain"):
                y.update(lower=0.1, upper=0.11)
    all_pass = grade.decisions(audit, 148)
    assert all_pass["improves"] and all_pass["substitute"]
    panels["reading"]["paired"]["gain-ink/photograph"]["lower"] = -0.06
    threshold = grade.decisions(audit, 148)
    assert not threshold["substitute"] and threshold["improves"]
    recount.check_rule(audit | dict(decision=threshold), fit)


def test_address_and_scheduling(monkeypatch):
    arm, task = "gain", emit.SCENES
    for args in (("ink", task, 0), (arm, "", 0), (arm, task, -1), (arm, task, 1)):
        with pytest.raises(ValueError):
            write.root(*args)
    assert write.root(arm, task, 0).name == "00000"
    monkeypatch.setattr(emit, "schedule", lambda *args: [])
    record = {"reports": {task: dict(schedule="bad", cases=1, groups=1)}}
    with pytest.raises(ValueError):
        list(seal.walk([], task, record, True))
