"""TRAIN-only verification of the exact location gradient on restored retinal scores.

The manual calculation uses only arrays, normalized probabilities and grouped sums.
Compare all coordinates, including endpoint padding and invalid choices, in double.
"""

from pathlib import Path
import sys

import numpy as np
import torch

from . import course as k, study as s
from .study import c, o


def softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()


def derivatives(page, left, right, lengths, need, hits, recall, valid, sizes):
    value = 0.0
    gradients = ds, dl, dr, db = [
        np.zeros_like(x) for x in (page, left, right, lengths)
    ]
    valid = valid.astype(bool)
    p = np.zeros(len(page))
    p[valid] = softmax(page[valid])
    exact = hits.any(1) & valid
    candidates = int(exact.sum())
    if not candidates:
        m = (recall == recall[valid].max()) & valid
        M = p @ m
        ds[:] = 0.25 * (p - p * m / M)
        return -0.25 * np.log(M), gradients, dict(answers=0, routes=0, hit_windows=0)
    t = np.zeros_like(p)
    windows = []
    count = 0
    for j in np.nonzero(valid)[0]:
        n = int(sizes[j])
        a, w = np.nonzero(np.arange(n)[:, None] + np.arange(len(lengths)) < n)
        b = a + w
        q = softmax(left[j, a] + right[j, b] + lengths[w])
        h = hits[j, a] & (w == need - 1)
        count += len(q)
        assert h.sum() == hits[j].sum()
        t[j] = q[h].sum()
        windows.append((j, a, b, w, q, h))
    M, T = p @ exact, p @ t
    value = -np.log(M) - np.log(T)
    ds[:] = 2 * p - p * exact / M - p * t / T
    for j, a, b, w, q, h in windows:
        g = (p[j] / T) * q * (t[j] - h)
        np.add.at(dl[j], a, g)
        np.add.at(dr[j], b, g)
        np.add.at(db, w, g)
    return (
        value,
        gradients,
        dict(answers=int(hits.sum()), routes=count, hit_windows=candidates),
    )


def compare(logits, lengths, batch):
    cols, _, _, _, _, n, hits, recall, valid, sizes = batch
    b, pages = valid.shape
    page, left, right = (
        v.detach().double().reshape(b, pages, *v.shape[1:]).requires_grad_(True)
        for v in logits
    )
    bias = lengths.detach().double().requires_grad_(True)
    assert cols == left.shape[-1]
    probabilities = k.nav.energy(left, right, bias, sizes)
    zeros = torch.zeros(b, pages, 2)
    loss, _ = k.nav.objective(
        page, probabilities, zeros, zeros[:, 0], n, hits, recall, valid, 0.0
    )
    arguments = (page, left, right, bias)
    grads = torch.autograd.grad(loss, arguments)
    results = []
    js = []
    values = []
    for i in range(b):
        result, derivatives0, counts = derivatives(
            *(v[i].detach().numpy() for v in arguments[:3]),
            bias.detach().numpy(),
            int(n[i]),
            *(v[i].numpy() for v in (hits, recall, valid, sizes)),
        )
        values.append(result)
        results.append(counts)
        js.append(derivatives0)
    manual = [np.stack(row) / b for row in zip(*js, strict=True)]
    manual[-1] = manual[-1].sum(0)
    deltas = [
        float(np.max(np.abs(j - g.numpy()))) for j, g in zip(manual, grads, strict=True)
    ]
    shift = [float(np.abs(j.sum(-1)).max()) for j in manual]
    diagnostics = dict(
        loss=abs(float(loss.detach()) - float(np.mean(values))),
        coordinates=sum(v.numel() for v in grads),
        maximum_difference=deltas,
        common_shift=shift,
    )
    assert max(diagnostics["loss"], *deltas, *shift) < 2e-11
    return results, diagnostics


def main(terminal):
    proof = s.path("kernel")
    lean = Path("research/formal/ReadingNavigation.lean")
    b, files = s.begin(
        "derivatives",
        o.S / "navigation.py",
        *k.SOURCES,
        s.path("predict"),
        s.R / "derivatives.py",
        lean,
        proof,
    )
    receipt = s.read("predict", terminal)
    pre = s.read("preflight", receipt["preflight"])
    lessons = s.read("lessons", pre["lessons"])
    table = k.table(lessons, "lessons", True)
    assert c.digest(lean.read_bytes()) in proof.read_text()
    assert len(table) == lessons["rows"]
    room = k.base("cpu")
    net, count = k.model(room)
    assert count == receipt["parameters"]
    key = "predict.safetensors"
    net.install(k.cv.answer.load(s.W / key, receipt["files"][key]))
    net.eval().requires_grad_(False)
    state = k.state(lessons, room)
    summary = []
    cases = []
    for start in range(0, 48, 6):
        batch = k.assemble(table, np.arange(start, start + 6), "cpu")
        w, x, n, q, *_ = batch
        with torch.no_grad():
            v, a, e, _ = net(state, x, n, q, w)
        some, diagnostics = compare((v, a, e), net.length, batch)
        summary.extend(some)
        cases.append(diagnostics)
    assert len(summary) == 48
    s.publish(
        "derivatives",
        b,
        files,
        predict=terminal,
        training=True,
        original_order=True,
        first=len(summary),
        repeated=sum(z["answers"] > 1 for z in summary),
        different_pages=sum(z["hit_windows"] > 1 for z in summary),
        weak=sum(z["answers"] == 0 for z in summary),
        intervals=sum(z["routes"] for z in summary),
        coordinates=sum(z["coordinates"] for z in cases),
        batches=cases,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
