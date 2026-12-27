from itertools import product
import numpy as np
import pytest
from research.candidate_feedback import grade, recount, timing, release


def test_certification():
    assert grade.certificate([5.0, 3.0], [1.0, -1.0])["certified"]
    assert not grade.certificate([5.0, 3.0], [1.0, 1.0])["certified"]
    assert grade.certificate([5.0, 3.0], [1.0, np.nextafter(1.0, 0.0).item()])[
        "certified"
    ]
    assert not grade.certificate([], [])["comparable"]
    for n in (2, 3):
        states = list(product([1.0, -1.0, 2.0], repeat=n))
        for t in states:
            for s in states:
                r = grade.certificate(t, s)
                assert r["certified"] == recount.safe(t, s)
                if r["certified"]:
                    assert t.index(max(t)) == s.index(max(s))


def test_clock():
    x = np.ones((3, 5, 128), dtype=np.int64)
    x[:, 0, :] *= 3
    stats = timing.bootstrap(x, draws=16)
    assert stats["median"] == [384e-9] + 4 * [128e-9]
    assert tuple(stats["intervals"]) == release.MODES[1:]
    for row in stats["intervals"].values():
        assert row["ci"] == [3.0, 3.0]


def test_scores(monkeypatch):
    monkeypatch.setattr(grade, "DRAWS", 2000)

    def row(key, expected, first):
        return dict(
            doc=key,
            first=first,
            solved={name: name in expected for name in release.ARMS},
        )

    D = [
        row("a", ("predict", "shared"), False),
        row("a", ("relay", "shared"), True),
        row("b", ("predict", "relay"), False),
    ]
    r = grade.compare(D)
    assert len(r) == 14
    assert r["predict-shared"]["delta"] == 0.0 and r["predict-shared"]["ci"] == [
        -0.5,
        1.0,
    ]
    assert r["predict-first"]["delta"] == pytest.approx(1 / 3)
    assert r["relay-open"]["gains"] == 2
