"""A full-size reversible optimizer check, mask and complete codebook checks."""

import sys
import numpy as np
import torch
from equisymbol.document_eye import full_vision as v
from equisymbol import code
from . import study as h, training as t, batches as a
from .study import c, ENERGY


def proof():
    # Every difference corresponds to a nonzero polynomial. Enumerate all,
    # rather than inferring a minimum from distances of a small set.
    digit = code.encode(np.arange(code.CAPACITY))
    zeros = (digit[1:] == 0).sum(1)
    counts = np.bincount(zeros)
    assert zeros.max() == 3
    x = v.lattice(code.CAPACITY).double()
    exact = (13 * zeros - 8) / 96
    error = float(np.max(np.abs((x[1:] @ x[0]).numpy() - exact)))
    assert error < 2e-7
    return dict(
        capacity=code.CAPACITY,
        used=v.SIZE,
        zero_counts=counts.tolist(),
        max_error=error,
        max_norm_error=float((x.norm(dim=1) - 1).abs().max()),
        minimum_distance_squared=130 / 96,
    )


def main(pin):
    tick, b = h.start(
        "preflight",
        *h.model_code(),
        h.path("collect"),
        h.R / "preflight.py",
        h.R / "training.py",
        gpu=True,
    )
    detail = proof()
    torch.set_float32_matmul_precision("highest")
    before = ENERGY.energy()
    run = t.Course(pin)
    first = run.first()
    rows = {}
    initial = mask = None
    for kind in h.ARMS:
        work = t.Fit(run, kind)
        state = work.model
        if initial is None:
            initial = work.initial
        assert initial == work.initial
        row, hidden = work.update(first)
        if mask is None:
            mask = hidden
        assert torch.equal(mask, hidden) and torch.isfinite(row).all()
        assert set(t.LOG) and tuple(row.shape) == (len(t.LOG),)
        assert work.initial != t.fingerprint(state)
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in state.parameters()
        )
        state.eval()
        with torch.no_grad():
            x, _, valid = first
            y = x.clone()
            y[..., : v.D + v.DETAIL].masked_fill_(hidden[..., None], 0)
            assert torch.equal(
                state.codes(x, valid, hidden), state.codes(y, valid, hidden)
            )
            theta = state(x, valid)[0]
            sampled = state.logits(theta[valid][:256])
            logits = sampled.softmax(-1)
            gap = float((logits.sum(-1) - 1).abs().max().item())
            assert gap < 2e-6
            k = v.first(sampled)[1]
            assert torch.equal(
                k, sampled.argsort(dim=1, descending=True, stable=True)[:, :5]
            )
        assert t.initialize(kind, run.reference)[1] == initial
        rows[kind] = dict(
            update=row.cpu().tolist(), counts=t.count(state), normalization=gap
        )
    assert torch.cuda.max_memory_allocated() < 23 << 30
    h.finish(
        "preflight",
        tick,
        b,
        collect=pin,
        initial=initial,
        plan=run.digest,
        batch=a.COUNT,
        mask=c.digest(mask.cpu().numpy().tobytes()),
        order=list(run.order.shape),
        steps=run.steps,
        terms=t.LOG,
        arms=rows,
        code=detail,
        board=ENERGY.measure(before),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
