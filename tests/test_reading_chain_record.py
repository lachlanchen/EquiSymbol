"""The proof of search and the proof of the actual comparison are distinct."""

from collections import Counter
import numpy as np
import pytest

from research.reading_chain import seal, grade, fit
from equisymbol.reading_chain import Links


def test_trace_edges():
    table = Links(
        8192, np.array([1, 2, 8194], np.int32), np.array([3, 2, 9], np.uint16)
    )
    records = np.array(
        [
            [96, 97, 96, 2, 0, 0, 0],
            [98, 98, 98, 0, 0, 0, 0],
            [42] * 3 + [0] * 4,
            [-1] * 3 + [0] * 4,
        ],
        "<i4",
    )
    counts = Counter()
    seal.check_optical(records.tobytes(), table, 8250, counts)
    assert counts["forward_units"] == 5 and counts["forward_changes"] == 1
    assert counts["positions"] == 3 and counts["grid"] == 2 and counts["lines"] == 1
    records[0, 3] = 7
    with pytest.raises(AssertionError):
        seal.check_optical(records.tobytes(), table, 8250, Counter())


def test_all_paths():
    hole = 128
    rows = np.array([2, 1, 1], np.int32)
    cols = np.array([0, 0, 2], np.int32)
    bonus = np.array([50, 40, 90], np.int64)
    x = np.zeros((2, 128))
    x[:, 1:] = -30.0
    y = np.full((2, 64), -120.0)
    y[:, :3] = 0.0
    assert tuple(fit.all_sites([96, 97], (x, y), rows, cols, bonus, hole)) == (97, 98)
    assert tuple(fit.all_sites([96, 97], (x, y), cols, rows, bonus, hole)) == (98, 97)


def test_store_and_resample():
    observations = []
    yes = dict(exact=True, f1=1.0, delivered=True, readable=True, learned=False)
    no = dict(yes, exact=False, f1=0.0)
    for group in grade.GROUPS:
        faces = grade.hx.p.e.VIEW if group in ("en", "zh") else grade.hx.p.sheets.STYLES
        for m in ("forward", "local", "backward"):
            ok = m == "forward" and group != "displaced"
            for i in range(128):
                for view in faces:
                    observations.append(
                        dict(
                            i=i,
                            group=group,
                            mode=m,
                            view=view,
                            changed=False,
                            events=[yes if ok else no, no],
                            both=False,
                            marks=20,
                            edits=int(not ok),
                            seconds=1.0,
                            opened=0.2,
                        )
                    )
    runs, delta = grade.compare(observations)
    assert len(observations) == 3840
    assert np.allclose(delta["new"]["forward-backward"]["edit_reduction"], 0.05)
    assert delta["new"]["forward-displaced"]["exact"] == [0.5] * 3
    assert grade.decide(runs, delta)["qualified"]
