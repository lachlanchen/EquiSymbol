import pytest
from research.reading_volume.measure import compare


def test_score_drift_never_hides_a_different_return():
    a = {
        "decision": {
            "order": (0, 2),
            "start": 1,
            "bank_mass": 0.3,
            "log_partition": 2.3,
            "probability": 0.6,
        },
        "boxes": [[1, 2, 3, 4]],
        "ink": "reply",
    }
    b = dict(a, decision=dict(a["decision"], probability=0.6 + 1e-12))
    assert compare(a, b)["probability"] == [0.6, 0.6 + 1e-12]
    for c in (
        dict(b, decision=dict(b["decision"], start=0)),
        dict(b, ink="other"),
        dict(b, decision=dict(b["decision"], bank_mass=float("nan"))),
    ):
        with pytest.raises(ArithmeticError):
            compare(a, c)
