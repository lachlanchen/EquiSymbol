"""Check real gradients, training order, extreme lengths and the untouched baseline."""

import gc
import sys
import numpy as np
import torch

from equisymbol.document_eye import bonds
from research.document_eye import preflight
from . import study as s, learn as k
from .learn import m, u, n
from .study import c, ENERGY


def check(kind, config, data):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    run = k.Session(kind, config)
    base = data.group([0], True, "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        original = run.model.body(base.data)[:2]
        predicted = run.model(base.data)
        assert all(
            torch.equal(x, y) for x, y in zip(original, predicted[:2], strict=True)
        )
        law = n.law(predicted.delivered(int(base.data.counts[0])))
        mask = base.answer[0, : len(law.p)].bool().cpu().numpy()
        terms = n.conditional(
            bonds.EPS + (1 - 2 * bonds.EPS) * predicted.logits.sigmoid().double(),
            predicted.r.double(),
            base.answer,
        )
        diff = np.max(
            abs(law.log_terms(mask) - np.log(terms[0, : len(law.p)].cpu().numpy()))
        )
        assert diff < 2.0e-11, diff
    masks = []
    buf = []
    grad = 0.0
    for j, sample in enumerate(
        (preflight.mock(), data.group([0], False, "cuda"), base)
    ):
        stats, hidden = run.step(sample, j + 1, 3)
        if any(p.grad is None for p in run.parameters):
            raise AssertionError("Missing gradient")
        assert float(stats[-1]) > 0
        if run.model.coupled:
            grad = max(grad, float(run.model.edge.weight.grad.norm()))
        masks.append(c.digest(hidden.cpu().numpy().tobytes()))
        buf.append(stats)
    assert (grad > 0) == run.model.coupled
    assert u.digest(run.model) != run.start
    check = k.example(run.model, base)
    blank = n.Reader(m.PageReader(u.context.Reader(u.a.SIZE, 11)), run.model.coupled)
    blank.load_state_dict(run.model.state_dict())
    assert all(
        torch.equal(x, y)
        for x, y in zip(check, k.example(blank.cuda(), base), strict=True)
    )
    peak = int(torch.cuda.max_memory_allocated())
    assert peak < 23 * 2**30
    return dict(
        kind=kind,
        counts=run.counts,
        initial=run.initial,
        start=run.start,
        masks=masks,
        match=True,
        discarded=True,
        terms=float(diff),
        edge_gradient=grad,
        metrics=k.metrics(buf),
        peak=peak,
        reserved=torch.cuda.max_memory_reserved(),
    )


def main(pin):
    assert pin == s.ROSTER
    t, b = s.start(
        "preflight", s.R / "preflight.py", s.R / "train.py", *s.training(), gpu=True
    )
    old, config, roster = s.sources()
    before = ENERGY.energy()
    data = u.Data(config["streams"])
    assert len(data.units) == 11105
    scopes = {kind: check(kind, config, data) for kind in s.ARMS}
    a, d = scopes.values()
    assert a["masks"] == d["masks"] and a["start"] == d["start"]
    assert a["counts"]["trainable"] == old["totals"]["trainable"]
    assert [
        len(groups) for groups in u.schedule(data.lengths, config["budget"])
    ] == config["steps"]
    board = ENERGY.measure(before)
    assert len(bonds.points()[0]) == 42
    s.finish(
        "preflight",
        t,
        b,
        roster=pin,
        earlier=s.FIELD,
        scopes=scopes,
        plans=roster["n"],
        streams=config["streams"],
        board=board,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
