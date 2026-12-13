import numpy as np
import pytest
from research import audit_stream_drawing_answers as audit
from research import grade_stream_drawing_answers as earlier


def test_two_sides():
    r = dict(images=["left", "middle", "right"], head="山", pronunciation="shān", order=[2, 0])
    a = dict(raw="山 sha\u0304n", images=["right", "left"], valid=True, stop="eos")
    assert audit.literal(a, True, r, 0)["main"]
    for item in (
        dict(a, images=["left", "right"]),
        dict(a, stop="cap"),
        dict(a, raw=a["raw"] + "[G2]"),
        dict(a, raw="山 shàn"),
    ):
        assert not audit.literal(item, True, r, 0)["main"]
    assert not audit.literal(a, True, r, 1)["main"]
    assert not audit.literal(a, False, r, 0)["main"]


def test_paired_bootstrap_replay():
    n = 256
    generator = np.random.default_rng(40)
    d = generator.integers(n, size=(10000, n))
    v = generator.binomial(n=1, p=0.6, size=(n, 2))
    u = generator.binomial(n=1, p=0.6, size=(n, 2))
    report = earlier.contrast(v, u, d)
    assert audit.verify_interval(v, u, d, report) == (report["interval"][0] > 0)
    with pytest.raises(AssertionError):
        audit.verify_interval(v, u, d, dict(report, gains=1024))
    raw = generator.binomial(n=1, p=0.5, size=(n, 2, len(audit.METRICS)))
    audit.counts(raw, earlier.summarise(raw))
    audit.counts(raw[:0], earlier.summarise(raw[:0]))
