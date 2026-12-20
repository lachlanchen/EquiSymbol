import pytest

from research.continuous_ink import panel as p, browser


def test_gate():
    t = p.compare_cost(
        dict(segmented=dict(build_s=1.1), continuous=dict(build_s=2.9)),
        dict(median_s=2),
        dict(median_s=1.4),
    )
    assert t["panels_to_recover"] == 3
    a = dict(
        items=52,
        comparisons=200,
        identical=200,
        max_abs=0.0,
        equal_prompts=52,
        equal_packets=52,
        equal_runs=416,
        runs=416,
        history=dict(segmented=52, continuous=52),
        timing=t,
    )
    assert p.passed(dict(untouched=a, predict=a))
    for invalid in (
        dict(identical=199),
        dict(equal_runs=415),
        dict(timing=dict(saved_s=0)),
        dict(max_abs=0.1),
    ):
        assert not p.passed(dict(untouched=a, predict=a | invalid))


def test_read(tmp_path):
    root = tmp_path / "one"
    for name in ("a", "b"):
        path = root / name
        path.mkdir(parents=True)
        (path / "test.bin").write_bytes(b"packet")
        p.c.save(
            path / "reply.json",
            dict(
                model=name,
                files={"test.bin": p.c.sha(path / "test.bin")},
                optics={"question": {"seconds": len(name), "cells": 100}},
            ),
        )
    same = browser.read(root)
    assert same["a"] == same["b"] and same["a"]["optics"]["question"] == {"cells": 100}
    (root / "b" / "test.bin").write_bytes(b"x")
    with pytest.raises(ValueError):
        browser.read(root)
