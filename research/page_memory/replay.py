"""Training-only check before the language comparison. This is not a fitted reader."""

from __future__ import annotations
import os
import numpy as np
import torch
from safetensors.torch import load_file
from research.stream_legend import read, sha, write
from research.document_reading import course
from research.one_field import learn as earlier
from equisymbol import scan_intervals as coverage
from equisymbol.page_memory import PageReader
from equisymbol.geometry_system import reconstruct
from . import prepare as a, learn

OUT = a.PUBLIC / "replay.json"


def replay(corpus):
    # Use each actual address exactly once. The comparison includes no prediction.
    trie, hashes, pin = a.lexicon()
    order = earlier.orders(corpus)
    n, key = course.digest(order)
    assert (n, key) == (54194, "4514adaa7d1a156b321d15d82e99a8a72576b21a48fbd88d34ef4dfb43de7091")
    stress = learn.stress_samples(corpus, order)
    largest = []
    for t in stress:
        idx, columns = corpus.indexes(t)
        assert len(idx) == t.windows
        largest.append(dict(rows=t.windows, columns=columns, width=t.width))
    seen = np.zeros(len(corpus.windows), np.int32)
    for k, t in order:
        idx, ncols = corpus.indexes(t)
        assert max(corpus.lengths[idx]) <= ncols
        expected = np.repeat(np.array(t.views), corpus.queries[list(t.views), 1])
        assert np.array_equal(corpus.windows[idx, 7], expected)
        np.add.at(seen, idx, 1)
    assert np.all(seen == 6)
    return dict(
        steps=n,
        order=key,
        stress=largest,
        fields=int(len(seen)),
        checks=int(seen.sum()),
        passes=6,
        lexicon=pin,
    )


def model():
    master = read(a.HEADER)["files"]["reader"]
    f = a.HEADER.parent / master["path"]
    assert sha(f) == master["sha256"]
    state = load_file(f)
    stub = {k: v for k, v in state.items() if not k.startswith(("layers.4.", "layers.5."))}
    body = reconstruct(32768, stub)
    assert body.fuse.weight.abs().max() > 0
    return PageReader(body, "page")


def first(corpus, windows):
    query = next(i for i, z in enumerate(corpus.queries) if z[1] == windows and z[-1] == 0)
    start, _, width, *_ = corpus.queries[query]
    job = course.Selection((query,), windows, int(width))
    scan, batch = corpus.scan(job)
    f = scan.field
    points = corpus.windows[start : start + windows]
    q = int(points[0, 1])
    digits = int(np.max(points[:, 2] + points[:, 3]))
    plan = coverage.Windows(q, digits)
    assert list(plan) == [(o, o + n) for n, o in points[:, 2:4]]
    ledger = np.zeros(digits)
    for i, (begin, end) in enumerate(plan):
        k = f.marks[i, : q + end - begin].long() & 1023
        assert int(k.max()) < int((f.words[i] != 1).sum())
        ledger[begin:end] += scan.coverage[i, q : q + end - begin].numpy()
    assert np.all(ledger == 1)
    return job, dict(
        ordinal=query, width=int(width), runs=int(f.words.shape[1]), marks=digits, windows=windows
    )


def check(corpus):
    torch.manual_seed(learn.SEED)
    net = model()
    a1, meta1 = first(corpus, 1)
    a2, meta2 = first(corpus, 2)
    sample = [(meta1, a1), (meta2, a2)]
    body = learn.io.signature(net.base)
    with torch.no_grad():
        for record, task in sample:
            scan, _ = corpus.scan(task)
            expected = net.base(scan.field)
            assert torch.equal(net.eval()(scan), expected)
            assert expected.isfinite().any(1).all()
            record["identity"] = True
    # Memory gradients at both depths. The updates are discarded.
    net.train()
    params = list(net.added().values())
    opt = torch.optim.AdamW(params, lr=0.0003)
    before = learn.io.signature(net)
    steps = []
    for j in range(1, 4):
        result, n = learn.step(net, opt, a2, corpus, j, 32)
        assert n == 1 and result.isfinite().all()
        steps.append(result.tolist())
    assert learn.io.signature(net) != before and learn.io.signature(net.base) == body
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    assert all(layer.keys.weight.grad.abs().max() > 0 for layer in net.memory)
    memory = net.eval()
    control = PageReader(net.base, "local").restore(learn.weights(net))
    with torch.no_grad():
        s, _ = corpus.scan(a1)
        assert torch.equal(control(s), memory(s))
        u, _ = corpus.scan(a2)
        x, y = control(u), memory(u)
        assert not torch.equal(x, y)
        error = (x[x.isfinite()] - y[x.isfinite()]).abs().max().item()
    return dict(
        source="first four of six layers from Bound, for wiring only",
        manifest=a.PREFIX,
        samples=[meta1, meta2],
        single_same=True,
        two_maximum_difference=error,
        shared_before_after=body,
        uncommitted_updates=steps,
        extra=sum(p.numel() for p in params),
        reset=True,
    )


def main():
    cg, clock = a.common.setup([OUT], cpu=True)
    a.verified(learn.TRAIN)
    dataset = learn.PageData(torch.device("cpu"))
    stamp = replay(dataset)
    trial = check(dataset)
    result = dict(
        training=learn.TRAIN,
        code={k: sha(k) for k in (*learn.FILES, "research/page_memory/replay.py")},
        address=stamp,
        trial=trial,
        cost=a.common.cpu_cost(cg, clock),
    )
    write(OUT, result)
    print(
        "complete",
        stamp["steps"],
        trial["two_maximum_difference"],
        trial["extra"],
        result["cost"],
        sha(OUT),
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
