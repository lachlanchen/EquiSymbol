"""Count indistinguishable labelled pairs and check the two fitted retrievers.

Training only. Each key is the full physical feature record in both directions.
The byte comparisons use no approximate hash or learned representation.
"""

from __future__ import annotations
from collections import Counter
from math import log
from time import perf_counter
import sys
import numpy as np
import torch

from equisymbol import evidence_pair as model, evidence_runs as runs
from research.stream_legend import sha, write
from . import features as f, fit

PROTOCOL = f.data.PUB / "indistinguishability.md"
PIN = "3df2010c644aa7fea9698027c1227b61e268d08396e3d61e7dd25332c730eb9f"
OUT = f.data.PUB / "separation.json"
ARMS = ("individual", "linked")


@torch.inference_mode()
def witness():
    """Realize the signed linear scorer using two channels per GeLU stage."""
    net = model.PairIndex().eval()
    for t in net.parameters():
        t.zero_()
    for j, sign in enumerate((1, -1)):
        net.encoder[0].weight[j, 0] = sign
        net.encoder[2].weight[j, :2] = torch.tensor([sign, -sign])
        for offset in (0, 24):
            net.compare[0].weight[j, offset : offset + 2] = torch.tensor([2 * sign, -2 * sign])
        net.compare[0].weight[j, 2 * 24 + 2] = 2 * sign
        net.compare[2].weight[j, :2] = torch.tensor([sign, -sign])
    net.compare[4].weight[0, :2] = torch.tensor([1, -1])
    return net


@torch.inference_mode()
def cycles():
    net = witness()
    summary = []
    # The query names 0. The predecessor n-1 is fixed and never the answer.
    # Every other heading occurs once in a different body.
    for n in range(4, runs.LIMIT + 1):
        previous = None
        margin = float("inf")
        for k in range(1, n - 1):
            order = [0, k] + [i for i in range(1, n - 1) if i != k] + [n - 1]
            dest = dict(zip(order, order[1:] + [0], strict=True))

            def ink(i):
                return np.full((1, 32, 32), i + 5, dtype=np.uint8)

            a = runs.images(ink(0), [(ink(i), ink(dest[i])) for i in range(n)])
            if previous is not None:
                assert np.array_equal(a[:, 0], previous)
            previous = a[:, 0]
            assert a[k, 1, 2] == 1.0 and a[0, 0, 0] == 1.0
            scores = net(torch.from_numpy(a[None]))[0].numpy()
            edge = a[:, 1:, 2]
            expected = 2 * (a[:, None, 0, 0] + a[None, :, 0, 0]) + edge + edge.T
            assert np.max(np.abs(scores - expected)) < 2.0e-6
            masked = np.triu(np.ones((n, n), dtype=bool), 1)
            masked[0, k] = False
            margin = min(margin, float(scores[0, k] - scores[masked].max()))
        assert margin > 0.99999
        summary.append(dict(pages=n, cases=n - 2, least_margin=margin))
    return summary


def ids(x, n, linked):
    """Canonical reversible key per pair, retaining every supplied channel."""
    features = [x[i, 0].tobytes() for i in range(n)]

    def key(i, j):
        a, b = features[i], features[j]
        if linked:
            a += x[i, 1 + j].tobytes()
            b += x[j, 1 + i].tobytes()
        return (a, b) if a <= b else (b, a)

    return [key(i, j) for i in range(n) for j in range(i + 1, n)]


def summary():
    return {name: Counter() for name in ("queries", *ARMS)}


def inspect(x, n, i, j, outputs, report, hist):
    assert 0 <= i < j < n <= runs.LIMIT
    ii, jj = np.triu_indices(n, 1)
    t = i * (2 * n - i - 1) // 2 + j - i - 1
    assert ii[t] == i and jj[t] == j
    pair = {}
    hits = []
    forced = []
    for arm in ARMS:
        z = outputs[arm][ii, jj]
        keys = ids(x, n, arm == "linked")
        assert len(keys) == len(z) and np.isfinite(z).all()
        by = {}
        k = delta = ties = 0
        for addr, value in zip(keys, z.tolist(), strict=True):
            if addr == keys[t]:
                k += 1
            prior = by.setdefault(addr, value)
            if value != prior:
                ties += 1
                delta = max(delta, abs(value - prior))
        assert k >= 1
        forced.append(k)
        hist[arm][str(k)] += 1
        top = float(z.max())
        correct = bool(z[t] == top)
        strict = bool(correct and (z == top).sum() == 1)
        hit = int(z.argmax()) == t
        loss = log(float(np.exp(z.astype(np.float64) - top).sum())) + top - float(z[t])
        hits.append(hit)
        pair[arm] = dict(
            candidate_pairs=len(z),
            distinct=len(by),
            duplicate=len(z) - len(by),
            forced=int(k > 1),
            strict=int(strict),
            inclusive=int(correct),
            first=int(hit),
            ideal_mass=1 / k,
            loss_floor=log(k),
            loss=loss,
            different_scores=ties,
            max_score_gap=delta,
            loss_violations=int(loss + 1.0e-10 < log(k)),
        )
    assert forced[0] >= forced[1]
    for key in (
        "all",
        "unique" if forced[0] == 1 else "resolved" if forced[1] == 1 else "remain",
        *(["collision"] if forced[0] > 1 else []),
    ):
        r = report[key]
        r["queries"].update(n=1, gains=int(hits[1] and not hits[0]), losses=int(hits[0] and not hits[1]))
        for arm in ARMS:
            a = r[arm]
            values = pair[arm].copy()
            a["max_score_gap"] = max(a["max_score_gap"], values.pop("max_score_gap"))
            a.update(values)


@torch.inference_mode()
def main(source, individual, linked, registration):
    cg = f.data.src.bounds(6, False)
    t = perf_counter()
    if not __debug__ or sha(PROTOCOL) != registration or registration != PIN or OUT.exists():
        raise ValueError("Require the original plan and a fresh destination")
    data = f.verify(source)
    assert data["shape"][0] == 76502
    bound = dict(zip(ARMS, [individual, linked], strict=True))
    results = cycles()
    nets = {}
    for arm, pin in bound.items():
        info = fit.verify(arm, pin)
        assert info["binding"]["features"] == source and info["examples"] == 76502
        nets[arm] = model.Selector.load(fit.target(arm)[1], mode=arm, checksum=info["weight"]).net
    x = np.load(f.DIR / f.FILES[0], mmap_mode="r", allow_pickle=False)
    y = np.load(f.DIR / f.FILES[1], allow_pickle=False)
    assert list(x.shape) == data["shape"] and y.shape == (len(x), 3)
    report = {name: summary() for name in ("all", "unique", "collision", "resolved", "remain")}
    hist = {arm: Counter() for arm in ARMS}
    for start in range(0, len(x), fit.BATCH):
        batch = x[start : start + fit.BATCH].copy()
        assert np.isfinite(batch).all() and not np.signbit(batch).any()
        output = {
            arm: net(torch.from_numpy(batch), individual=arm == "individual").numpy()
            for arm, net in nets.items()
        }
        for r, case in enumerate(batch):
            n, i, j = map(int, y[start + r])
            inspect(case, n, i, j, {k: v[r] for k, v in output.items()}, report, hist)
        if start % (fit.BATCH * 32) == 0:
            print("training", start, round(perf_counter() - t, 1), flush=True)
    for group, v in report.items():
        n = v["queries"]["n"]
        if n:
            for arm in ARMS:
                s = v[arm]
                for name in ("ideal_mass", "loss_floor", "loss"):
                    s[name] /= n
                s["duplicate_fraction"] = s["duplicate"] / s["candidate_pairs"]
    assert (
        report["all"]["queries"]["n"]
        == len(x)
        == sum(report[k]["queries"]["n"] for k in ("unique", "resolved", "remain"))
    )
    assert sha(PROTOCOL) == PIN
    cost = f.data.src.receipt(cg, t)
    assert cost["seconds"] < 900 and cost["swap_bytes"] == 0
    write(
        OUT,
        dict(
            source=source,
            weights=bound,
            rule=PIN,
            code=sha(__file__),
            cycles=results,
            totals=report,
            orbits=hist,
            cost=cost,
        ),
    )
    print("training", report["all"]["queries"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
