"""A fresh base restore and all three passes, without development selection."""

from time import perf_counter
import sys
import torch
from safetensors.torch import load_file, save

from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore
from . import study as s, preflight as pre, course
from .course import learn, MODES
from .study import c

BIND = [*pre.CODE, s.R / "fit.py"]


def history_prefix(history, epochs):
    length = len(history) // epochs
    row = []
    assert length * epochs == len(history)
    for start in range(0, len(history), length):
        rec = learn.summary(
            [
                torch.tensor(q, dtype=torch.float32)
                for q in history[start : start + length]
            ]
        )
        row.append(rec)
    return row


def main(mode, pin, other=None):
    assert mode in MODES and bool(other) == (mode == MODES[1])
    inputs = [c.check(s.path("preflight"), pin)]
    if other:
        first = s.read(MODES[0], other)
        assert first["preflight"] == pin
        inputs.append(s.path(MODES[0]))
    t, b = s.begin(mode, *BIND, *inputs, gpu=True)
    checks = s.read("preflight", pin)
    doc = s.read("course", checks["course"])
    data, order, plan = course.open_data(doc)
    ix, raw = data[mode]
    abc = course.previous.tapes().abc
    meter = pre.earlier.s.earlier.energy.energy()
    start = perf_counter()
    net = rotary(restore.restore(abc, seed=s.SEED))
    initial = learn.signature(net)
    assert initial == checks["initial"] and checks["base"] == restore.WEIGHTS
    assert pre.frozen(net) == checks["body"] and net.count() == checks["params"]
    loaded = perf_counter() - start
    print(mode, net.count(), len(plan), initial, round(loaded, 2), flush=True)
    history, stats = learn.fit(net, ix, raw, order, plan)
    epochs = history_prefix(history, course.EPOCHS)
    assert all(rec["targets"] == doc["totals"][mode]["target"] for rec in epochs)
    assert (
        stats["steps"] == doc["updates"]
        and stats["targets"] == doc["totals"][mode]["target"] * course.EPOCHS
    )
    assert pre.frozen(net) == checks["body"]
    terminal = learn.signature(net)
    assert terminal != initial
    name = mode + ".safetensors"
    log = mode + ".learning.gz"
    files = {
        name: c.install(s.W / name, lambda f: f.write(save(net.delta_state()))),
        log: c.rows(s.W / log, learn.records(history, plan)),
    }
    fresh = load_file(str(c.check(s.W / name, files[name])))
    assert all(torch.equal(fresh[k], v) for k, v in net.delta_state().items())
    print("finished", mode, terminal, epochs, flush=True)
    record = dict(
        preflight=pin,
        course=checks["course"],
        mode=mode,
        files=files,
        weights=files[name],
        inputs=doc["questions"],
        padded=doc["padded"],
        training=stats,
        epochs=epochs,
        body=checks["body"],
        initial=initial,
        terminal=terminal,
        params=net.count(),
        load=loaded,
    )
    if other:
        assert first["terminal"] != terminal
        assert all(
            record[k] == first[k]
            for k in ("inputs", "padded", "initial", "params", "body", "course")
        )
        record["previous"] = other
    s.finish(mode, t, b, board=meter, **record)


if __name__ == "__main__":
    main(*sys.argv[1:])
