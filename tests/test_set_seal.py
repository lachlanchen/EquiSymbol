from dataclasses import asdict
import math
from types import SimpleNamespace

import numpy as np
import orjson
import pytest
from equisymbol import set_reading as law
from research.answer_sets import seal as h, emit as e


def freeze(keys, x):
    d = law.choose(keys, x)
    return e.table(x, d), orjson.loads(
        orjson.dumps({**asdict(d), "nearest_gap": float(d.nearest_gap)})
    )


@pytest.mark.parametrize("n", [1, 5, 96, 256, 1023, 4096])
def test_reconsider(n):
    rng = np.random.default_rng(30)
    x = np.zeros((n, 96))
    x[:, 0] = math.log(2) / n
    if n >= 5:
        x[:-2, 2] = rng.uniform(size=n - 2) * 12.0 / n
        x[:2, 1] = 0.38
        x[:-4, 4] = 0.1 / n
    text = "o" * n
    payload, d = freeze(text, x)
    assert h.modes(payload, text, d) >= 0.0
    if n >= 5:
        d["pooled"][0]["start"] += 1
        with pytest.raises(AssertionError):
            h.modes(payload, text, d)


def test_skipped_sum():
    x = np.zeros((7, 96))
    x[:2, 1] = [0.34, 0.35]
    keys = "x" * 7
    y, d = freeze(keys, x)
    assert not d["inspected"]
    h.modes(y, keys, d)
    z = np.frombuffer(y, "<f8").copy()
    z[1] = 0.7
    d["total"] = 0.7
    with pytest.raises(AssertionError):
        h.modes(z.tobytes(), keys, d)
    response = e.response(
        SimpleNamespace(
            observation=SimpleNamespace(photographed=False),
            page=7,
            prompt=2,
            items=(),
            mode=law.choose(keys, x),
            proposal=x,
            timings={},
        ),
        h.c.digest,
    )
    assert (
        d["nearest_gap"] == orjson.loads(orjson.dumps(response))["mode"]["nearest_gap"]
    )


def test_positive_tail_and_first_tie():
    x = np.zeros((6, 96))
    x[:, 0] = [0.36, 0.36, 0.92, 0.0, 0.0, 1.0e-190]
    keys = "aacaaa"
    y, d = freeze(keys, x)
    h.modes(y, keys, d)
    assert d["pooled"][0]["places"] == 3
    assert d["pooled"][0]["start"] == 0
    assert [v["start"] for v in d["individual"]] == [2]
    with pytest.raises(AssertionError):
        h.modes(y, "abcdef", d)
