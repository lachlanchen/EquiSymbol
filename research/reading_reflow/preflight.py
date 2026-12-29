"""Check one real bilingual optical batch against an independent double-precision calculation."""

import math
import sys

import numpy as np
import torch

from . import study as s, train as t
from .study import c
from .train import o


@torch.no_grad()
def reference(net, ink, points, y, keys, arm):
    # A copied model ensures that running moments do not change the tested state.
    import copy

    m = copy.deepcopy(net)
    loc, fields = m(ink)
    odds = loc[:, :, 0].double()
    gate = odds.sigmoid()
    owners = points[:, :, 0].double().div(2).floor().long()
    all_sites = torch.arange(odds.shape[1], device=ink.device)
    distance = (owners[:, :, None] - all_sites).abs()
    dist, winner = distance.min(1)
    allowed = (dist <= int(arm == "region")) & (distance == dist[:, None]).sum(1).eq(1)
    batch, tick = allowed.nonzero(as_tuple=True)
    target = winner[batch, tick]
    # The key and camera are evaluated as in the float path. Use a direct
    # product of success masses for the small neighbourhoods, then sum logs.
    tiled = m.key(fields[batch, tick])
    logits = ((tiled @ keys[1:].T) * m.scale()).double()
    shape = logits.softmax(-1)
    label = y[batch, target]
    choice = shape[
        torch.arange(len(batch), device=ink.device), (label - 1).clamp_min(0)
    ]
    gap = loc[batch, tick, 3].double().sigmoid()
    name = torch.where(label == 0, gap, (1 - gap) * choice)

    def cost(e):
        return torch.where(e <= 0.15, e.square() / 0.30, e - 0.075)

    offset = (
        points[batch, target, 0].double() / 2 - tick - 0.5 - loc[batch, tick, 1]
    ).abs()
    width = ((points[batch, target, 1].double() / 16).log() - loc[batch, tick, 2]).abs()
    good = name * (-cost(offset) - 2.0 * cost(width)).exp()
    addr = (batch * y.shape[1] + target).long()
    # All admissible marks on a tiny interval are summed before the product.
    terms = torch.zeros(y.numel(), dtype=torch.float64, device=ink.device)
    terms.index_add_(0, addr, gate[batch, tick] * good / (1.0 - gate[batch, tick]))
    mass = -(torch.log1p(-gate).sum() + terms.log().sum()) / y.numel()
    return float(mass), len(batch)


def main(pin):
    tick, b = s.begin(
        "preflight",
        *t.bind(),
        s.R / "preflight.py",
        "tests/test_reflow_law.py",
        gpu=True,
    )
    board = s.energy.energy()
    spec = s.read("strips", pin)
    assert spec["confirmed"] == {k: True for k in s.LANG}
    order = t.plan()
    assert all(
        np.array_equal(np.sort(p.ravel()), np.arange(t.d.N))
        for p in order.reshape(o.STEPS, -1)
    )
    buf, geo, labels = t.data(spec, o.BATCH)
    assert int((labels == 0).sum()) > 0
    results = {}
    initial = None
    for arm in o.ARMS:
        torch.manual_seed(s.SEED)
        m, keys = t.original(spec)
        state = t.fingerprint(m)
        if initial is None:
            initial = state
        assert state == initial
        opt = t.optimizer(m)
        raw, points = o.jitter(
            buf, geo, torch.Generator(device="cuda").manual_seed(s.SEED)
        )
        assert raw.shape == (o.BATCH, 32, t.d.W)
        exact, sites = reference(m, raw, points, labels, keys, arm)
        with torch.no_grad():
            import copy

            native = float(
                o.objective(copy.deepcopy(m), raw, points, labels, keys, arm)[0]
            )
        assert math.isfinite(native) and abs(exact - native) < 0.002, (
            arm,
            exact,
            native,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, info = o.objective(m, raw, points, labels, keys, arm)
        loss.backward()
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True, foreach=True
            )
        )
        params = list(m.parameters())
        assert all(v.grad is not None for v in params) and norm > 0
        opt.step()
        assert t.fingerprint(m) != initial
        mixed = info.tolist()
        assert all(math.isfinite(v) for v in mixed) and abs(native - mixed[0]) < 0.2
        results[arm] = dict(
            exact=exact,
            fp32=native,
            mixed=mixed,
            norm=norm,
            sites=sites,
            tensors=len(params),
        )
        print(arm, results[arm], flush=True)
        del params, m, keys, loss, opt
    assert t.fingerprint(t.original(spec)[0]) == initial
    assert results["region"]["exact"] <= results["point"]["exact"]
    assert results["region"]["sites"] > results["point"]["sites"] == o.BATCH * t.d.M
    s.finish(
        "preflight",
        tick,
        b,
        board=board,
        verified=True,
        strips=pin,
        initial=initial,
        order=c.digest(order.tobytes()),
        results=results,
        steps=o.TOTAL,
        batch=o.BATCH,
        first_lr=o.rate(1),
        peak_lr=o.rate(o.WARM),
        last_lr=o.rate(o.TOTAL),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
