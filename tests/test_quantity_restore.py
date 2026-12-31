"""Guard the operator supervision comparison against changing its updates."""

import numpy as np
from research.answer_address import restore
from research.quantity_restore import train


def test_same_steps_and_old_geometry_check():
    assert train.steps_match()
    assert train.reproduce is restore.reproduce


def test_repeated_source_cannot_hide_an_omission():
    files = {"result_only-batches.bin": "same"}
    plan = {"digest": "same", "presented": [2, 2, 16]}
    counts = [np.ones(2), np.ones(2), np.array([8, 8])]
    assert train.structure(files, plan, counts)
    counts[2] += [1, -1]
    assert not train.structure(files, plan, counts)
    counts[2] -= [1, -1]
    plan["digest"] = "different"
    assert not train.structure(files, plan, counts)
