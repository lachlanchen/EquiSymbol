import pytest
from research.predictable_marks import seal as s


def check(take, method="predict"):
    s.verify_positions(
        dict(
            pictures=[90],
            positions=98,
            locations=[take],
            original=[[9, 10]],
            encoded=[[9, 10]],
            kept=len(take),
            model_positions=8 + len(take),
        ),
        dict(planes=[dict(grid=[1, 18, 20], n=90)]),
        method,
    )


def test_kept_locations():
    check(list(range(90)), "full")
    even = [k for k in range(90) if (k // 10 + k % 10) % 2 == 0]
    for k in ("grid", "predict", "linear", "displaced"):
        check(even, k)
    replace = sorted(set(even[1:]) | {3})
    for wrong in [replace, even[::-1], even + [89], even[:-1], even[:-1] + [90]]:
        with pytest.raises(AssertionError):
            check(wrong)
    with pytest.raises(AssertionError):
        check(even, "small")


def test_cross_panel_guard():
    p = dict(
        status="emitted",
        request="a",
        proof=dict(writing="a", ids="b"),
        view=dict(positions=8, pictures=[4], original=[[2, 2]]),
    )
    s.compatible(p, {**p, "request": "other"}, "displaced")
    for arm in ("full", "small", "linear", "grid", "predict"):
        with pytest.raises(AssertionError):
            s.compatible(p, {**p, "request": "other"}, arm)
    with pytest.raises(AssertionError):
        s.compatible(p, {**p, "proof": dict(writing="other")}, "displaced")


def test_replay_gets_original_bound_without_altering_record(monkeypatch):
    monkeypatch.setattr(s.responses, "replay", lambda z, r, seen: r)
    raw = {"id": 7}
    assert s.replay_fixed(None, raw, set()) == {"id": 7, "limit": 48}
    assert raw == {"id": 7}
    with pytest.raises(ValueError):
        s.replay_fixed(None, dict(raw, limit=47), set())
