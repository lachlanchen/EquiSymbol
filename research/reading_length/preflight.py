"""Training-only check of stopped scores, all derivatives and probability mass."""

import sys
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol.reading_length import model as j, law
from equisymbol.reading_on import model as m
from research.reading_on import course as k, preflight as check
from . import kernel, setup, study as z
from .study import o, s


def agree(batch, net, room):
    x, n, q, y, mask = batch
    net.eval()
    with torch.no_grad():
        encoded = m.features(room.reader.language, room.basis, x, n, q)
        g, p, a, d = net.scores(
            room.basis, F.pad(y[:, :-1], (1, 0)), x, net.prepare(encoded)
        )
        ll = net(room.basis, x, y, encoded)
        state = j.initial(x)
        left = law.limits(x)
        totals = []
        scores = []
        for t in range(y.size(1)):
            draw, move = j.base(g[:, t], p[:, t], a[:, t], d[:, t], left, False)
            chosen, state, _ = j.decide(x, state, draw, move, net.size, y[:, t])
            totals.append(chosen[:, 6])
            scores.append(chosen[:, 3].log())
        norm = float((torch.stack(totals) - 1).abs().max())
        log = (torch.stack(scores, 1) * mask).sum(1)
        drift = float(((ll - log).abs() / (1 + ll.abs())).max())
        assert norm < 2e-5 and drift < 4e-4, (norm, drift)
        pending = []
        cached = net.generate(room.basis, x, encoded, limit=12, pending=pending)
        fresh = net.generate(room.basis, x, encoded, limit=12, cache=False)
        assert torch.equal(cached[:, :, :3], fresh[:, :, :3])
        r = law.committed(x, cached[:, :, 0].long(), pending)
        err = float((r[:, :, 0] - cached[:, :, 7]).abs().max())
        assert err < 2.0e-6
    return dict(
        normalization=norm,
        causal_error=drift,
        advance_error=err,
        decisions=int(mask.sum()),
        derivatives=kernel.compare(x, y, (g, p, a[:, :, 0], d)),
    )


def main(parent):
    t, bound = z.begin(
        "preflight",
        z.R / "kernel.py",
        z.R / "preflight.py",
        z.R / "fit.py",
        o.R / "preflight.py",
        *z.SOURCES,
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    start = s.energy()
    fixtures = kernel.fixtures("cuda")
    print("fixtures", fixtures, flush=True)
    control, roster, room, lessons = setup.original(parent)
    net = setup.create(lessons, room)
    before = k.weight_hash(net)
    shared = setup.match(net)
    assert control["initial"] == shared
    row = lessons.batch(np.arange(4), room.device)
    checks = agree(row, net, room)
    capacity = check.check_train(lessons, net, room)
    assert k.weight_hash(net) == before
    dims = k.dimensions(net, room.reader)
    assert dims["writer"] == control["parameters"]["writer"] + law.LIMIT * (m.D + 1)
    print(dims, capacity, checks, flush=True)
    z.publish(
        "preflight",
        t,
        bound,
        parent=parent,
        roster=control["roster"],
        basis=control["preflight"],
        kernels=fixtures,
        epoch=lessons.sizes,
        arms=dict(
            length=dict(
                initial=before,
                shared=shared,
                parameters=dims,
                training=capacity,
                check=checks,
            )
        ),
        decisions=lessons.decisions,
        updates=0,
        board=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
