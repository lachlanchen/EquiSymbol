"""Bound memory, cache drift, initial weights and teacher forcing on each task."""

import sys
from time import perf_counter

import torch
from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore
from research.answer_runs import preflight as earlier
from research.written_numbers.preflight import frozen, peak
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
    "tests/test_direct_questions.py",
    "research/written_numbers/preflight.py",
]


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
