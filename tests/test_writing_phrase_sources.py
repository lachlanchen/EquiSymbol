"""No held files. The physical search tests use tiny constructed code arrays."""

from pathlib import Path
import numpy as np
import pytest
from research.writing_phrases import source, material as m


def test_training_only():
    with pytest.raises(ValueError):
        source.download("out_answer.csv", {})
    with pytest.raises(ValueError):
        source.download("test.txt", {})


def test_group_removal():
    a, b = m.filter_by_group(
        np.array([1, 3, 1, 2]),
        np.array([False, False, True, False, False, False, False]),
    )
    assert a.tolist() == [False, True, False, False]
    assert b.tolist() == [False, True, True, True, False, False, False]


def test_window_and_literal_screen(tmp_path: Path):
    compiler = m.held.compiler(tmp_path)
    base = np.arange(1, 65)
    testing = np.stack([base, base + 64])
    mask = testing.copy()
    mask[:, 30:34] = 0
    options = np.zeros((2, 10, 4))
    # The only match is visible after filling the last possible alternative.
    options[0, 9] = base[30:34]
    opt = [options]
    trials = np.zeros((5, 64), dtype=np.uint16)
    trials[0, 16:40] = base[16:40]
    trials[1, 16:39] = base[16:39]
    trials[2] = testing[1]
    trials[3] = m.s.V
    trials[4, :24] = base[5:29]
    same, found = m.screened(trials, compiler, [mask], opt, tmp_path)
    assert same.tolist() == [False, False, True, False, False]
    assert found[0].tolist() == [True, False, True, False, True]
    # At this site an originally blank field can have no fully known 24-run.
    mask[:] = 0
    same, found = m.screened(trials, compiler, [mask], opt, tmp_path)
    assert not same.any() and not found.any()
