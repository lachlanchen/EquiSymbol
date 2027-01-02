"""One complete scheduled pass. Fit no camera, lexical or base-language weights."""

import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save
from equisymbol.phrase_ink import restore
from equisymbol.answer_runs.tape import rotary
from research.phrase_ink import learn
from . import study as s, course, preflight
from .study import c


def main(pin):
    t, b = s.begin(
        "fit",
        *preflight.CODE,
        s.R / "fit.py",
        c.check(s.path("preflight"), pin),
        gpu=True,
    )
    pre = s.read("preflight", pin)
    doc = s.read("course", pre["course"])
    ix, data, abc = course.open_data(doc)
    cap = pre["cap"]
    order, plan = learn.batches.schedule(ix, cap)
    for name, x in ((learn.ORDER, order), (learn.BATCH, plan)):
        assert s.file(pre, name).read_bytes() == x.astype("<i4").tobytes()
    assert len(plan) == pre["updates"] and len(order) == doc["train"]["lines"] > 0
    assert np.all(ix[order, 0] % 1024 != 0)
    board = s.earlier.energy.energy()
    start = perf_counter()
    model = rotary(restore.restore(abc, seed=s.SEED))
    initial = learn.signature(model)
    assert (
        initial == pre["initial"]
        and model.count() == pre["params"]
        and pre["base"] == restore.WEIGHTS
    )
    load = perf_counter() - start
    print("new run", len(order), len(plan), initial, round(load, 3), flush=True)
    original = learn.replay(model, ix, data, cap)
    print("before", original, flush=True)
    history, result = learn.fit(model, ix, data, order, plan)
    assert result["targets"] == doc["train"]["answers"]
    final = learn.replay(model, ix, data, cap)
    assert original["targets"] == final["targets"] == doc["calibration"]["answers"]
    terminal = learn.signature(model)
    assert terminal != initial and len(history) == len(plan)
    print("after", result, final, terminal, flush=True)
    files = {
        learn.LOG: c.rows(s.W / learn.LOG, learn.records(history, plan)),
        learn.WEIGHTS: c.install(
            s.W / learn.WEIGHTS, lambda f: f.write(save(model.delta_state()))
        ),
    }
    s.finish(
        "fit",
        t,
        b,
        board=board,
        preflight=pin,
        course=pre["course"],
        bank=pre["bank"],
        load_s=load,
        base=restore.WEIGHTS,
        params=model.count(),
        initial=initial,
        terminal=terminal,
        files=files,
        calibration=dict(frozen=original, adapted=final),
        train=result,
        rate=learn.RATE,
        cap=cap,
        torch=torch.__version__,
        improved=final["mean_nats"] < original["mean_nats"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
