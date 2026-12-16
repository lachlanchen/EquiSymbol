"""Size fixed, discarded updates on the real device before training."""

from __future__ import annotations
import gc
import sys
from time import perf_counter
import numpy as np
import torch

from research.glyph_law.future import engine as f
from research.glyph_law.fit import joules
from research.stream_legend import sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

BUDGET = 6600
TIMING_SEED = 8125932
SPREAD = 192


def level(per_step):
    if not np.isfinite(per_step) or per_step <= 0:
        raise ValueError("Need an actual measured cost")
    return next((k for k in f.COUNTS if k * per_step <= BUDGET), None)


def trial(owner, parent, started):
    start = energy(owner.gpus)
    if f.PROBE.exists():
        raise FileExistsError("Preserve the original timing")
    f.old.admit(owner)
    cert = f.source(parent)
    plan, full = f.order(f.STAGE)
    batches = f.old.Batches.open(plan, owner.device)
    probes = {}
    indices = np.random.Generator(np.random.PCG64(TIMING_SEED)).choice(
        len(plan.batch), SPREAD, replace=False
    )
    extremes = f.src.stressful(plan)
    for arm in f.ARMS:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        worker = f.Trainer(batches, cert, arm)
        initial = f.src.state_hash(worker.net.predict)
        assert f.src.state(worker.teacher) == cert["variant"]
        steps = {}
        for k in sorted(set(extremes.values())):
            r, active, draw = worker.update(k)
            assert active == int(plan.batch[k]["active"])
            v = r.tolist()
            assert 0 <= v[3] <= v[2] <= active
            steps[k] = dict(active=active, draw=draw, metrics=v, peak=torch.cuda.max_memory_allocated())
        print("sized", arm, max(x["peak"] for x in steps.values()), flush=True)
        torch.cuda.synchronize()
        t = perf_counter()
        for k in indices:
            worker.update(int(k))
        torch.cuda.synchronize()
        measured = perf_counter() - t
        assert all(p.grad is not None and torch.isfinite(p).all() for p in worker.net.parameters())
        assert all(p.grad is None for p in worker.teacher.parameters())
        assert f.src.state(worker.teacher) == cert["variant"]
        assert f.src.state_hash(worker.net.student) != cert["variant"]["state"]
        assert f.src.state_hash(worker.net.predict) != initial
        probes[arm] = dict(
            initial_predictor=initial,
            steps=steps,
            updates=len(indices),
            seconds=measured,
            usage=f.old.limits(started, 2100),
        )
        print("measured", arm, measured, measured / len(indices) * f.STAGE, flush=True)
        del worker
    common = {v["initial_predictor"] for v in probes.values()}
    assert len(common) == 1
    clean = f.initialized(cert, "cpu")
    assert f.src.state(clean.student) == cert["variant"]
    seed = f.src.state_hash(clean.predict)
    assert seed in common
    del clean
    rate = max(v["seconds"] / v["updates"] for v in probes.values())
    selected = level(rate)
    note = None
    if selected:
        prefix, note = f.order(selected)
        note.update(estimate=rate * selected, counts=f.census(batches.archive, prefix))
        assert note["actions"] == note["counts"]["active"] and note["counts"]["eligible"] > 0
    end = energy(owner.gpus)
    receipt = dict(
        registered=f.PROTOCOL,
        engine=f.pins(),
        original=cert,
        code=sha(__file__),
        input=f.old.SOURCE,
        full=full,
        torch=str(torch.__version__),
        arms=f.ARMS,
        initial_predictor=seed,
        stress=extremes,
        spread=indices.tolist(),
        seed=TIMING_SEED,
        probes=probes,
        maximum_seconds_per_update=rate,
        budget=BUDGET,
        admitted=bool(selected),
        selected=note,
        reset=True,
        start=start,
        end=end,
        board_joules=joules(start, end),
        cost=f.old.limits(started, 2100),
    )
    write(f.PROBE, receipt)
    print("terminal", sha(f.PROBE), bool(selected), selected, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the signed Shared continuation SHA256")
    started = perf_counter()
    with job(0.78) as owner:
        trial(owner, sys.argv[1], started)
