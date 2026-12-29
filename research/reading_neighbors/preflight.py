"""Verify a real full-width training batch and reset all state."""

import sys
import numpy as np
import torch
from equisymbol.document_eye import neighbors as n
from . import study as h, learning as m
from .study import c, s


def main(reservation):
    ts, b = h.start("preflight", h.R / "preflight.py", *m.dependencies(), gpu=True)
    torch.set_float32_matmul_precision("highest")
    power = s.energy()
    run = m.Run(reservation)
    plan = run.schedule
    first = [plan[j][1] for j in range(8)]
    sizes = run.train.sizes
    heavy = max(
        (v for e, v in plan if e == 0),
        key=lambda x: ((int(sizes[x].max()) + 7) // 8) * 8 * len(x),
    )
    initial = m.fingerprint(run.model)
    assert initial == run.initial
    details = []
    for idx in [heavy] + first:
        metrics = run.update(idx)
        assert torch.isfinite(metrics).all() and metrics[-1] > 0
        details.append(dict(zip(m.COLUMNS, metrics.cpu().tolist())))
    changed = m.fingerprint(run.model)
    assert changed != initial
    i = int(np.argmax(sizes))
    x, _ = run.train.item(i)
    model = run.model.eval()
    with torch.no_grad():
        y = n.read(model, run.prior, x, control=True)
        j = len(x) // 2
        edited = x.copy()
        edited[j] = x[0]
        assert not np.array_equal(edited[j], x[j])

        def state(x, model=model, prior=run.prior):
            a = torch.tensor(x, device="cuda")[None]
            return model.predict(
                a,
                torch.ones(a.shape[:2], device="cuda", dtype=torch.bool),
                model.bank(prior),
            )[0][0]

        first, second = state(x), state(edited)
        delta = (second - first).abs().amax(-1).cpu().numpy()
        assert delta[j] == 0 and delta.max() > 0
        assert np.all(delta[np.abs(np.arange(len(x)) - j) > n.RADIUS] == 0)
        assert np.allclose(y.corrected[:, n.K : 2 * n.K].sum(1), 1)
    total = len(plan)
    params = sum(t.numel() for t in model.parameters())
    del state, model, run
    torch.manual_seed(h.SEED)
    check = n.Context()
    assert m.fingerprint(check) == initial
    h.publish(
        "preflight",
        ts,
        b,
        reservation=reservation,
        updated=changed,
        reset=initial,
        params=params,
        total=total,
        losses=details,
        local=dict(
            sites=len(x),
            changed=int(np.count_nonzero(delta)),
            max_change=float(delta.max()),
            own_change=float(delta[j]),
        ),
        measure=s.measure(power),
        plan_sha=c.digest(str(plan)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
