"""Bound memory, cache drift, initial weights and teacher forcing on each task."""

import sys
from time import perf_counter

import torch
import numpy as np
from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore
from research.answer_runs import preflight as earlier
from research.open_quote.training import digest
from . import course, study as s
from .course import MODES, learn
from .study import c

CODE = [
    *course.CODE,
    s.R / "preflight.py",
    "research/answer_runs/preflight.py",
    "research/phrase_ink/preflight.py",
    "research/open_quote/training.py",
    "tests/test_number_course.py",
    "tests/test_number_views.py",
]


def frozen(net):
    return digest({k: p for k, p in net.named_parameters() if not p.requires_grad})


def select(ix, order, plan):
    starts = np.r_[0, np.cumsum(plan[:, 0])]
    positions = np.argmax(plan[:, 0] * plan[:, 1])
    targets = np.argmax(
        [ix[order[i:j], 3].sum() for i, j in zip(starts[:-1], starts[1:], strict=True)]
    )
    return [int(positions), int(targets)]


def peak(net, ix, store, order, plan):
    choices = list(learn.batches.values(ix, order, plan))
    which = select(ix, order, plan)
    opt = learn.optimizer(net)
    updates = []
    for i in which:
        value = learn.run(net, store, choices[i], opt)
        metrics = learn.summary([value])
        assert metrics["targets"] == choices[i][0][:, 3].sum()
        updates.append(dict(step=i, batch=plan[i].tolist(), **metrics))
    trained = [p for p in net.parameters() if p.requires_grad]
    assert trained and all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in trained
    )
    net.zero_grad(set_to_none=True)
    return updates


def main(pin):
    t, b = s.begin("preflight", *CODE, c.check(s.path("course"), pin), gpu=True)
    doc = s.read("course", pin)
    data, order, plan = course.open_data(doc)
    meter = earlier.s.earlier.energy.energy()
    now = perf_counter()
    tape = course.previous.tapes()
    net = rotary(restore.restore(tape.abc, seed=s.SEED))
    assert net.count()["adapted"] == 1474560
    initial = learn.signature(net)
    body = frozen(net)
    reset = net.delta_state()
    loaded = perf_counter() - now
    print("body", body, "restored", loaded, flush=True)
    history = {}
    for mode in MODES:
        assert initial == learn.signature(net)
        ix, store = data[mode]
        cache = earlier.compare(net.eval(), tape.abc, store, ix)
        probes = peak(net.train(), ix, store, order, plan)
        assert initial != learn.signature(net)
        net.load_delta(reset)
        assert learn.signature(net) == initial
        assert not any(p.grad is not None for p in net.parameters())
        history[mode] = dict(probes=probes, cache=cache)
        print(mode, probes, flush=True)
    assert frozen(net) == body
    s.finish(
        "preflight",
        t,
        b,
        board=meter,
        course=pin,
        history=history,
        load=loaded,
        params=net.count(),
        body=body,
        initial=initial,
        base=restore.WEIGHTS,
        torch=torch.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
