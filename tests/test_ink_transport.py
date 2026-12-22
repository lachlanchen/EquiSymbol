"""Direct definitions on tiny frames. No network, reader, or publisher inputs."""

from contextlib import nullcontext
from types import SimpleNamespace
import itertools

import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue.ink_transport import Transport, SIZE
from research.ink_transport import moments, solve


def setup():
    g = torch.Generator().manual_seed(1200453)
    x, t, m = [
        torch.randn(n, 8, generator=g, dtype=torch.float64) for n in (55, 55, 17)
    ]
    y = torch.randint(17, (55,), generator=g)
    w = torch.rand(55, generator=g, dtype=torch.float64) + 0.001
    k = [torch.arange(17) // n for n in (8, 4, 2)]
    stats = moments.Moments(8, 17, chunk=11)
    for i in range(0, len(x), 7):
        stats.add(x[i : i + 7], t[i : i + 7], w[i : i + 7], y[i : i + 7])
    a, rec = stats.close()
    metric, report = moments.frame(m, k, a["counts"], limit=4)
    a["odds"] = metric
    assert rec["sites"] == 55 and abs(rec["weight"] - float(w.sum())) < 1e-10
    return x, t, m, y, w / w.sum(), k, a, report


def test_group_log_odds():
    x, t, m, y, w, k, a, r = setup()
    p = 0.5 * (np.bincount(y.numpy(), minlength=len(m)) / len(y) + 1 / len(m))
    G = torch.zeros(8, 8, dtype=torch.float64)
    for idx in [*k, torch.arange(len(m))]:
        mu = [
            sum(p[j] * m[j] for j in range(len(m)) if idx[j] == idx[i])
            / p[idx == idx[i]].sum()
            for i in range(len(m))
        ]
        for i, j in itertools.product(range(len(m)), repeat=2):
            delta = mu[i] - mu[j]
            G += p[i] * p[j] * torch.outer(delta, delta) / 8
    torch.testing.assert_close(
        G.diagonal().mean(), torch.tensor(r["mean_eigenvalue"], dtype=torch.float64)
    )
    torch.testing.assert_close(
        G / G.diagonal().mean() + torch.eye(8) * 1e-6, a["odds"], rtol=1e-11, atol=1e-12
    )
    assert len(r["levels"]) == 4


def test_group_shift_and_unseen_label():
    x, t, m, y, w, k, a, r = setup()
    h = a["counts"].clone()
    h[-1] = 0
    G, _ = moments.frame(m, k, h)
    other, _ = moments.frame(m + 17.0, k, h)
    torch.testing.assert_close(G, other, rtol=1e-9, atol=1e-11)
    with pytest.raises(ValueError):
        moments.frame(m, k, torch.zeros_like(h))


@pytest.mark.parametrize("arm", ["state", "odds"])
@pytest.mark.parametrize("rank", [1, 4, 7])
def test_optimality_independent_svd(arm, rank):
    x, t, m, y, w, k, a, report = setup()
    W = w.sqrt()[:, None]
    X = (x - w @ x) * W
    D = ((t - x) - w @ (t - x)) * W
    torch.testing.assert_close(a["xx"], X.T @ X)
    torch.testing.assert_close(a["xd"], X.T @ D)
    torch.testing.assert_close(a["dd"], D.T @ D)
    pars, result = solve.solve(a, arm, rank)
    G = a["odds"] if arm == "odds" else torch.eye(8, dtype=torch.float64)
    lam = X.square().sum() / 8 * 0.01
    expanded = torch.cat((X, lam.sqrt() * torch.eye(8, dtype=torch.float64)))
    target = torch.cat((D, torch.zeros(8, 8, dtype=torch.float64)))
    # Solve on the rectangular design via QR and SVD, without normal equations.
    q, r = torch.linalg.qr(expanded)
    R = torch.linalg.cholesky(G)
    u, s, v = torch.linalg.svd(q.T @ target @ R)
    P = torch.linalg.solve(r, (u[:, :rank] * s[:rank]) @ v[:rank]) @ torch.linalg.inv(R)
    assert abs(float(s[:rank].square().sum()) - result["energy_optimum"]) < 1e-10
    torch.testing.assert_close(
        P, pars["left"].double() @ pars["right"].double(), rtol=1e-6, atol=1e-7
    )
    e = (
        (t - x)
        - pars["bias"].double()
        - (x @ pars["left"].double()) @ pars["right"].double()
    ) @ R
    torch.testing.assert_close(
        (w @ e.square().sum(1)).cpu(),
        torch.tensor(result["actual"]["data_loss"], dtype=torch.float64),
    )
    assert result["parameters"] == 8 * (2 * rank + 1)


def test_projector_only_and_cleanup():
    x, t, m, y, w, k, a, report = setup()
    params, _ = solve.solve(a, "odds", 3)
    obj = Transport(params)
    layer = (
        torch.nn.Linear(8, 17, bias=False, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    net = SimpleNamespace(lm_head=layer, training=False)
    z = x.bfloat16().reshape(5, 11, 8)
    before = layer(z)
    for crash in (False, True):
        with pytest.raises(ArithmeticError) if crash else nullcontext():
            with obj.enable(net):
                after = layer(z)
                with pytest.raises(RuntimeError):
                    with obj.enable(net):
                        pass
                if crash:
                    raise ArithmeticError()
        assert torch.equal(before, layer(z))
        assert torch.equal(after, layer(obj(z))) and not torch.equal(before, after)
        assert not obj.busy and not layer._forward_pre_hooks
    assert SIZE == 118784 and SIZE * 100 < 12124160
    with pytest.raises(ValueError):
        Transport({**params, "bias": torch.zeros(9)})


def test_full_classifier_addresses():
    from research.ink_transport import replay

    x, t, m, y, w, k, stats, _ = setup()
    params, _ = solve.solve(stats, "state", 2)
    layer = torch.nn.Linear(8, 151936, bias=False, dtype=torch.bfloat16)
    net = SimpleNamespace(lm_head=layer.eval().requires_grad_(False), training=False)
    with torch.inference_mode():
        rec = replay.compare(net, Transport(params), x.bfloat16(), y)
        assert rec["scores"] == len(y) * 151936
        assert 0 <= rec["actual_hits"] <= len(y)
        assert rec["max_state_error"] < 1e-5


def test_hooks_refuse_nested_updates():
    x, t, m, y, w, k, stats, _ = setup()
    params, _ = solve.solve(stats, "state", 2)
    layer = torch.nn.Linear(8, 17, bias=False, dtype=torch.bfloat16)
    net = SimpleNamespace(lm_head=layer.eval().requires_grad_(False), training=False)
    with Transport(params).enable(net), pytest.raises(RuntimeError):
        with Transport(params).enable(net):
            pass


def test_six_methods_are_distinct_after_scoring():
    from research.ink_transport import grade, recount
    from research.ink_prediction import study

    def mock(names):
        # Unique numbers in every input cell make any permutation observable.
        indices = {s: i * 103 for i, s in enumerate((*study.ARMS, "state", "odds"))}
        metrics = {s: indices[s] for s in names}
        paired = {}
        for s in names:
            for t in names[: names.index(s)]:
                for j, v in enumerate(("photograph", "typed")):
                    paired[f"{s}-{t}/{v}"] = indices[s] - 2 * indices[t] + j
            paired[s + "/photograph-typed"] = -indices[s]
        return dict(questions=5000, photos=3166, metrics=metrics, paired=paired)

    def fixture(names):
        return dict(transfer=mock(names), retention={"demo": mock(names)})

    frames = []
    for order in grade.ORDERS:
        x = fixture(order)
        raw = grade.scored(x, order, True)
        assert raw["transfer"] == recount.slab(
            fixture((*study.ARMS, "state", "odds"))["transfer"], order
        )
        frames.append(grade.scored(raw, order))
    total = grade.join(frames, fixture(study.ARMS))
    assert total == fixture((*study.ARMS, "state", "odds"))
    frames[0]["retention"]["demo"]["metrics"]["odds"] = -2
    with pytest.raises(ValueError, match="overlap"):
        grade.join(frames, fixture(study.ARMS))


def test_reject_rounded_or_open_interval():
    from research.ink_transport import grade, recount

    transfer = {"state": {}, "odds": {}}
    for m in ("state", "odds"):
        for j in ("original", "ink"):
            for k in ("photograph", "typed"):
                transfer[m + "-" + j + "/" + k] = {"lower": 0.01}
    transfer["odds-state/photograph"] = {"lower": 0.0}
    transfer["state-original/typed"] = {"lower": -0.01}
    transfer["odds-ink/photograph"] = {"lower": -0.01}
    for i in range(36 - len(transfer)):
        transfer[str(i)] = {}
    record = {"transfer": {"paired": transfer}, "retention": {}}
    for task in ("book", "reading", "wmt22/zh-en", "wmt22/en-zh"):
        record["retention"][task] = {
            "paired": {
                q + "-original/photograph": {"lower": 0.0} for q in ("odds", "state")
            }
        }
    d = grade.decisions(record, 12124160 / 118784)
    assert (
        not d["metric"] and not d["odds"]["substitute"] and not d["state"]["substitute"]
    )
    record["decision"] = d
    recount.check_rule(
        record,
        dict(
            models={q: {"parameters": 118784} for q in ("odds", "state")},
            original_parameters=8767123696,
            earlier_parameters=12124160,
        ),
    )
    record["decision"]["metric"] = True
    with pytest.raises(ArithmeticError):
        recount.check_rule(
            record,
            dict(
                models={q: {"parameters": 118784} for q in ("odds", "state")},
                original_parameters=8767123696,
                earlier_parameters=12124160,
            ),
        )
