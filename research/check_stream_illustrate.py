"""Check original model, exercise packing, teacher likelihood and derivatives on CPU."""

from __future__ import annotations
import sys
import time
import torch
import numpy as np
from radial.stream_codec import V
from radial.stream_illustrate import Session
from research import train_stream_illustrate as work
from research.emit_stream_inline import cpu, receipt

DEST = work.PUBLIC / "preflight.json"


def dense(model, net, table, b, lens, offset, n):
    # Generate dense text laws separately for each occupied slot of these
    # short batches. No use of sparse loss or packed queries.
    s = Session(model, b.ids, lens, b.occ is not None)
    h = s.states(net, table, b.ids, b.occ)
    key = s.keys(h, b.occ, use_field=True)
    answers = []
    for j in range(n):
        step = s.score(
            table,
            h[torch.arange(len(lens)), lens - 1 + torch.minimum(b.size - 1, torch.full_like(b.size, j))],
            key,
        )
        y = torch.zeros_like(lens)
        active = offset == j
        y[b.owner[active]] = b.target[active]
        answers.append(step.loss(y))
    values = torch.stack(answers, 1)
    return (values.masked_fill(torch.arange(n)[None] >= b.size[:, None], 0)).sum(1) / b.size


def run(data, replay):
    then = time.perf_counter()
    cg = cpu()
    if not __debug__ or DEST.exists():
        raise ValueError("Missing integrity check")
    torch.manual_seed(work.SEED)
    work.verify(data, replay)
    parent = work.restore("chosen", work.LANG, "cpu")
    net = parent.net
    table = net.dic().detach()
    r = work.load_reader(work.STROKE, "cpu")
    data_fit = work.Schedule("fit")
    sites = data_fit.idx
    ix = np.flatnonzero((sites["task"] == 1) & (sites["reply"] < 68))[:2]
    plain = np.flatnonzero((sites["task"] == 4) & (sites["reply"] < 48))[:2]
    source = np.load(work.DIR / "fit.ink.npy", allow_pickle=False)
    coords = sorted(
        set(
            a
            for j in ix
            for a in data_fit.bank[sites[j]["object"] : sites[j]["object"] + sites[j]["unique"]]
        )
    )
    matrix = work.features(r.model, torch.from_numpy(source[coords]), r.views).clone()
    drawings = torch.zeros(len(source), matrix.size(1))
    drawings[np.array(coords)] = matrix
    checks = []
    for name in work.ARMS:
        m = work.model(net.cfg, "cpu", name).requires_grad_(True)
        for group in [ix - 1, plain, ix]:
            item = work.batch(data_fit, group, drawings, "cpu")
            b, lens, offset, n = item
            assert len(group) == 2
            for j, i in enumerate(group):
                source_start = int(sites["start"][i])
                x = source_start + int(sites["prompt"][i])
                assert (
                    data_fit.ids[x : x + int(sites["reply"][i])].tolist()
                    == b.target[b.owner == j].tolist()
                )
                assert (b.ids[j, : lens[j]] >= V).sum() == sites["positions"][i]
            with torch.no_grad():
                expected = dense(m, net, table, *item)
            value = m.loss(net, table, *item)
            drift = float((value.detach() - expected).abs().max())
            if drift > 1e-5 or not torch.isfinite(value).all():
                raise ArithmeticError("Disagreement with dense likelihood")
            m.zero_grad(set_to_none=True)
            value.mean().backward()
            any_active = 0
            for p in m.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
                    any_active += p.grad.abs().sum().item() > 0
            assert any_active and not any(p.grad is not None for p in net.parameters())
            assert (b.occ is None) == (not any(sites["positions"][group]))
            checks.append(
                dict(
                    arm=name,
                    requests=group.tolist(),
                    actions=len(b.target),
                    dense_error=drift,
                    nonzero_gradient_tensors=any_active,
                )
            )
    work.write(
        DEST,
        dict(
            inputs=work.bindings(),
            script=work.sha(__file__),
            source=data,
            replay=replay,
            checks=checks,
            resources=receipt(cg, then),
        ),
    )
    print(
        "verified",
        work.sha(DEST),
        max(x["dense_error"] for x in checks),
        sum(x["actions"] for x in checks),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
