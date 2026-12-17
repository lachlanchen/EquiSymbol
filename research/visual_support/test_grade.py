from pathlib import Path

import pytest
import numpy as np
from . import emit, grade, train, course as c
from .test_utility import fixture


def example(i, language, absent, kind):
    views = {}
    for v in grade.VERSIONS:
        views[v] = {}
        for k in grade.ARMS:
            answer = (k == "always") or (not absent and (k == "context" or i % 2 == 0))
            views[v][k] = dict(accepted=answer, exact=not absent, spelled=not absent, failure=None)
    return dict(
        id=str((language, i, absent, kind)),
        group=str(i),
        passage=str(i),
        language=language,
        absent=absent,
        overlap={"past": i % 2 == 1},
        kind=kind,
        answers=views,
    )


def test_pairs_and_intervals():
    rows = []
    for i in range(16):
        rows += [
            example(i, "en", True, "dev"),
            example(i, "en", False, "dev"),
            example(i, "en", False, "retention"),
        ]
    report = grade.language(rows, "en", reps=1200)
    assert report["pairs"] == 16
    assert report["previously_unmatched"]["rows"] == 16
    assert all(report["decisions"].values())
    for v in grade.VERSIONS:
        before = report["intervals"][v]
        assert before["by_policy"]["context"]["correct_pairs"] == 16
        assert before["context_minus"]["confidence"]["utility"]["value"] == 0.25
        assert before["context_minus"]["scalar"]["pair"]["value"] == 0.5
        for row in rows:
            row["answers"][v]["context"].update(
                failure="technical", accepted=False, exact=False, spelled=False
            )
    after = grade.language(rows, "en", reps=1200)
    assert not any(after["decisions"].values())


def test_failed_camera_gets_no_credit():
    row = grade.decision(dict(failure="camera/ValueError"), None, None, None, None, None, None)
    for key in grade.ARMS:
        assert not grade.stats.indicators(row[key])["declined"]


def test_cutoff_ties():
    d = {"a": 0.12, "b": 0.2}
    assert emit.accept(d, {"a": {"threshold": 0.12}, "b": {"threshold": 0.3}}) == dict(
        a=True, b=False, always=True
    )
    with pytest.raises(AssertionError):
        emit.accept({"a": float("nan")}, {"a": {"threshold": 0.12}})


def test_recount(tmp_path, monkeypatch):
    x = fixture(658)
    rng = np.random.default_rng(41)
    scores = {k: rng.integers(-4, 7, size=658) for k in emit.KEYS}
    with (tmp_path / "calibration.npz").open("xb") as f:
        np.savez(f, truth=x.y.numpy(), language=x.language.numpy(), **scores)
    monkeypatch.setattr(c, "HOME", Path(tmp_path))
    import torch

    thresholds = {k: train.calibrate_head(torch.tensor(y), x) for k, y in scores.items()}
    grade.calibration(thresholds)
    thresholds["context"]["threshold"] += 1
    with pytest.raises(AssertionError):
        grade.calibration(thresholds)
