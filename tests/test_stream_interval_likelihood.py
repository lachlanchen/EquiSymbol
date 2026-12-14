"""Complete paths, not a fixed beam. Compare with all visual intervals."""

from dataclasses import replace
import math
import numpy as np
import pytest
import torch
from radial.stream_interval_likelihood import Likelihood, prepare, winner, INTERVAL, BAND
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_codec import END


class Bytes:
    words = [bytes([v]) for v in range(256)]

    @staticmethod
    def encode(text):
        return tuple(text.encode())


def legal(n, base=-9.0):
    s = np.full((n, INTERVAL), -np.inf)
    for i in range(n):
        s[i, : n - i] = base
    return s.ravel()


def test_reversals_and_stopping():
    s = legal(3)
    s[0] = 0.0
    s[1] = -0.1
    s[INTERVAL] = -0.4
    p = prepare("native", Bytes, "Which?", "abz", s)
    assert p.paths == ((97,), (97, 98), (98,))
    k = (
        (math.log(0.5), math.log(0.01)),
        (math.log(0.5), math.log(0.8), math.log(0.9)),
        (math.log(0.3), math.log(0.2)),
    )
    d = winner(p, k)
    assert d["first"]["address"] == 0 and d["stopped"]["address"] == 1
    assert p.upper < p.maximum
    for bad in [k[:-1], k[:2] + ((-0.5,),), k[:2] + ((float("nan"), -2.0),), k[:2] + (None,)]:
        with pytest.raises(ValueError):
            winner(p, bad)


def test_same_spelling_and_margin_ties():
    s = legal(3)
    s[INTERVAL] = s[0] = 0.0
    s[1] = -BAND
    p = prepare("native", Bytes, "?", "aab", s)
    assert len(p.paths) == 2 and len(p.candidates) == 3
    assert p.candidates[0][1] == p.candidates[2][1]
    result = winner(p, ((-1e6, -0.1), (0.0, 0.0, 0.0)))
    for m in result.values():
        assert m["ties"] == 3 and m["address"] == 0


def test_context_and_invalid():
    q = prepare("native", Bytes, "?", "行", legal(1))
    q = replace(q, capacity=len(q.ids) + 2)
    assert winner(q, (None,))["stopped"]["score"] == -9
    with pytest.raises(ValueError):
        winner(q, ((0.0, 0.0, 0.0, 0.0),))
    for i, val in [(0, -np.inf), (2, 0.0), (3, np.nan)]:
        s = legal(1)
        s[i] = val
        with pytest.raises(ValueError):
            prepare("native", Bytes, "?", "a", s)


def test_unbounded_enumeration():
    rng = np.random.default_rng(217)
    for n in (1, 4, 101):
        for _ in range(9):
            text = "".join(chr(0x400 + i) for i in range(n))
            s = legal(n)
            ok = np.isfinite(s)
            s[ok] = rng.normal(0.0, 2.0, ok.sum())
            p = prepare("native", Bytes, "?", text, s)
            # Every spelling is distinct. Choose legal probabilities for each branch
            # independently since the bound does not require normalization.
            k = rng.uniform(0, 1, len(s))
            args = []
            for i, j, _ in p.candidates:
                assert len(args) == j
                path = p.paths[j]
                args.append((math.log(k[i]),) + (0.0,) * len(path))
            truth = s + np.log1p(31 * k)
            for m in winner(p, tuple(args)).values():
                assert m["address"] == truth.argmax()
                assert abs(m["score"] - truth.max()) < 1e-13
                if p.legal > 1:
                    assert m["rival_upper"] >= np.sort(truth)[-2] - 1e-13


def test_real_decoder_matches_independent_forward():
    torch.manual_seed(17)
    m = (
        StreamLM(LanguageConfig(width=16, heads=2, kv=2, depth=2, hidden=48))
        .eval()
        .requires_grad_(False)
    )
    score = Likelihood("native", m, Bytes)
    plans = [score.prepare("图?", "雨water", legal(6, 0)), score.prepare("a?", "xy", legal(2, 0))]
    plans.append(replace(plans[1], capacity=1))
    result, cost = score.evaluate(plans, 90)
    assert cost["forwards"] > 1 and all(v is None for v in result[-1])
    for p, records in zip(plans[:2], result[:2], strict=True):
        for path, logs in zip(p.paths, records, strict=True):
            a = m(torch.tensor([p.ids + path]))[0, len(p.ids) - 1 :].log_softmax(-1)
            assert torch.allclose(
                torch.tensor(logs), a[torch.arange(len(a)), list(path) + [END]], rtol=0, atol=2e-5
            )


def test_omitting_rather_than_erasing_competitors():
    from radial.stream_interval_likelihood import normalize

    s = legal(3, -8.0)
    s[0] = 0.0
    plan = prepare("native", Bytes, "字", "wood"[:3], s)
    assert plan.legal == 6 and len(plan.candidates) == 1
    w = normalize(plan, ((0.0, 0.0),), s)["stopped"]
    truth = 32 / (32 + 5 * 12 * math.exp(-8))
    assert w["full_lower"] < truth < w["sparse"] < 1
    assert w["runner"] > 0.0
