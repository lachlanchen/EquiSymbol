"""Reset preflight using a real mixed batch. No held documents, checkpoint or model selection."""

from time import perf_counter
import gc
import sys

import torch
from . import study as s, learning as m, loss


def check(arm, x, y, order):
    fit = m.Fit(arm)
    initial = fit.initial
    counts = m.parameters(fit.net)
    # Use the original encoder coordinates. Test the decision, the full loss
    # and all first derivatives at those coordinates independently in double.
    with torch.no_grad():
        features = fit.net.eval().read(x[m.section()[[0, 32, 64]]])
    from copy import deepcopy

    small = deepcopy(fit.net.refine).double()
    code = loss.encode(y[m.section()[[0, 32, 64]]], x.device)
    p, h = (t.detach().double().requires_grad_(True) for t in features)
    params = (h, *small.parameters())
    pre = p.log_softmax(-1)
    sparse = loss.nll(pre, h, small, code)
    dense = torch.cat([pre[..., : m.g.EXT], pre[..., m.g.EXT :] + small.dense(h)], -1)
    reference = loss.ctc(dense, code.full, code.length)
    params = (p, *params)
    actual = torch.autograd.grad(sparse.sum(), params, retain_graph=True)
    expected = torch.autograd.grad(reference.sum(), params)
    error = max(
        float((a - b).abs().max()) for a, b in zip(actual, expected, strict=True)
    )
    diff = float((reference - sparse).abs().max().detach())
    with torch.no_grad():
        v, k = m.p.joint_choice(pre, h, small)
        d, r = dense.max(-1)
        assert torch.equal(k, r) and torch.allclose(d, v, atol=1.0e-10, rtol=0)
    assert error < 5.0e-7 and diff < 5.0e-7
    del expected, actual, small, sparse, reference, dense
    before = m.diagnostic(fit.net, x, y)
    times = []
    for j in range(20):
        t = perf_counter()
        q = order[j]
        log = fit.step(j + 1, x[q], y[q])
        times.append(perf_counter() - t)
    assert fit.initial != m.old.code(fit.net)
    blob = m.payload(fit.net)
    delta = m.restore(arm, blob, fit.net, x[m.section()])
    del fit
    gc.collect()
    assert initial == m.Fit(arm).initial
    return dict(
        initial=initial,
        parameters=counts,
        loss=diff,
        gradient=error,
        first=before,
        steps=len(times),
        times=times,
        last_loss=log,
        reset=True,
        restore=delta,
        bytes=len(blob),
    )


def main(pin):
    t, b = s.begin("preflight", *m.files(pin), s.R / "preflight.py", gpu=True)
    data = s.read("material", pin)
    board = s.energy.energy()
    x, y = m.arrays(data)
    order, digest = m.order()
    probes = {}
    for arm in s.ARMS:
        probes[arm] = check(arm, x, y, order)
        print(arm, probes[arm], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    assert (
        probes["pair"]["parameters"]["shared"]
        == probes["table"]["parameters"]["shared"]
        == 1983104
    )
    assert all(
        0 < sum(v["times"][-16:]) / 16 * m.TOTAL < 13200 for v in probes.values()
    )
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        material=pin,
        arms=probes,
        course=digest,
        qualified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
