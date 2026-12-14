from types import SimpleNamespace
import json
import numpy as np
import pytest
from radial.stream_script_extension import Changes, Sensor
from radial.stream_script_vote import DETAIL
from radial.stream_pointer_vision import INDEX


def capture():
    # Repeated appearance, different original readings in question and page
    log = Changes("日月𠮷")
    votes = np.zeros(2, DETAIL)
    votes["name"] = [2, 1]
    votes["replace"] = [True, False]
    votes["confidence"] = [0.751, 0.499]
    votes["origins"][:] = [0.04, 0.01, 0.95]
    original = np.zeros(4, INDEX)
    original["value"] = [2, 1, 0, 0]
    values = np.array([1, 2, 1, 2]), np.zeros((2, 2560), "u1"), original, votes
    log(*values)
    assert list(original["value"]) == [2, 1, 0, 0]
    return log, values


def test_observation_is_a_separate_reading_layer():
    log, _ = capture()
    data = log.report("𠮷", "月𠮷日", [0, 5, 6])
    assert json.loads(json.dumps(data)) == data
    assert data["changes"] == 1 and data["votes"] == data["unique"] == 2
    a, b = data["readings"]
    assert a["section"] == "question" and a["original"] is None
    assert a["planes"] == b["planes"] and not a["changed"] and b["changed"]
    assert b["section"] == "source" and b["position"] == 1 and b["original"] == 5
    assert b["earlier"] == "日" and b["reading"] == "𠮷"
    assert b["historical_score"] == pytest.approx(0.95)


def test_alignment_mismatch_and_accidental_reuse_refused():
    log, values = capture()
    with pytest.raises(ValueError, match="Reuse"):
        log(*values)
    for q, p, loc in [("𠮷", "月日日", None), ("𠮷", "月𠮷日", [0, 0, 2]), ("𠮷", "月𠮷日", [1])]:
        with pytest.raises(ValueError):
            log.report(q, p, loc)


def test_no_unscreened_attachment():
    with pytest.raises(ValueError, match="Unmatched"):
        Sensor(None, dict(classifiers={"native": "a"})).attach(SimpleNamespace(arm="native"), "b")
