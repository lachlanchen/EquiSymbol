"""Discarded full-batch stress and timing before the two small fits."""

import gc
import sys
from time import perf_counter

import numpy as np
import torch
from research.glyph_law.student import engine as f, check, rare
from research.glyph_law.fit import joules
from research.stream_legend import sha, write, read
from research.stream_runtime import job
from research.train_stream_corpus import energy

PROBE_LIMIT = 1800
FIT_LIMIT = 36000
ADMISSION = 34200
SPREAD = 256


def approved(primary, supplement):
    if (
        not __debug__
        or primary != rare.FIRST
        or primary != sha(f.AUDIT)
        or supplement != sha(rare.RESULT)
    ):
        raise ValueError("Authenticate both numerical checks")
    first = read(f.AUDIT)
    tail = read(rare.RESULT)
    assert first["protocol"] == f.PROTOCOL and first["engine"] == f.pins()
    assert first["code"] == sha(check.__file__) and first["torch"] == str(torch.__version__)
    assert tail["first"] == primary and tail["probe"] == sha(f.PUBLIC / "rare-probe.md") == rare.RULE
    assert tail["code"] == sha(rare.__file__)
    return dict(first=primary, supplement=supplement), first


def times():
    return np.linspace(0, f.STEPS - 1, SPREAD).round().astype(int).tolist()


def level(results):
    return set(results) == set(f.ARMS) and all(
        v["updates"] == SPREAD and 0 < v["seconds"] * f.STEPS / SPREAD < ADMISSION
        for v in results.values()
    )


def trial(owner, primary, supplement, started):
    start = energy(owner.gpus)
    if f.PROBE.exists():
        raise FileExistsError("Preserve the original resource probe")
    audits, first = approved(primary, supplement)
    f.old.admit(owner)
    cert = f.source()
    plan, design = f.order()
    assert cert == first["source"] and design == first["schedule"]
    probes = {}
    inputs = f.old.Batches.open(plan, owner.device)
    indices = times()
    extremes = sorted(set(design["stress"].values()))
    for arm in f.ARMS:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        worker = f.Trainer(inputs, cert, arm)
        assert worker.initial == first["initial"]
        stress = []
        for k in extremes:
            stats, n, draw = worker.update(k)
            stress.append(
                dict(
                    k=k,
                    active=n,
                    draws=draw,
                    values=stats.tolist(),
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
        torch.cuda.synchronize()
        clock = perf_counter()
        active = draws = 0
        measurements = []
        for k in indices:
            stats, n, draw = worker.update(k)
            measurements.append(stats)
            active += n
            draws += draw
        torch.cuda.synchronize()
        elapsed = perf_counter() - clock
        assert torch.isfinite(torch.stack(measurements)).all()
        assert all(p.grad is not None and torch.isfinite(p).all() for p in worker.net.parameters())
        assert all(int(s["step"].item()) == len(extremes) + SPREAD for s in worker.opt.state.values())
        assert f.src.state_hash(worker.net) != worker.initial["state"]
        if arm == "guided":
            assert f.src.state(worker.teacher) == cert["selected"]
            assert all(p.grad is None for p in worker.teacher.parameters())
        else:
            assert worker.teacher is None
        predicted = elapsed * f.STEPS / SPREAD
        probes[arm] = dict(
            steps=stress,
            updates=SPREAD,
            active=active,
            draws=draws,
            seconds=elapsed,
            projected=predicted,
            cumulative_usage=f.old.limits(started, PROBE_LIMIT),
        )
        print("measured", arm, elapsed, predicted, flush=True)
        del worker, measurements
    assert len({(r["active"], r["draws"]) for r in probes.values()}) == 1
    net, unused = f.initialized(cert, "cpu", False)
    assert f.src.state(net) == first["initial"] and unused is None
    end = energy(owner.gpus)
    accepted = level(probes)
    write(
        f.PROBE,
        dict(
            registered=f.PROTOCOL,
            original=cert,
            design=design,
            code=sha(__file__),
            audits=audits,
            engine=f.pins(),
            torch=str(torch.__version__),
            arms=f.ARMS,
            spread=indices,
            stress=extremes,
            initial=first["initial"],
            probes=probes,
            fit_limit=FIT_LIMIT,
            admission=ADMISSION,
            admitted=accepted,
            reset=True,
            start=start,
            end=end,
            board_joules=joules(start, end),
            cost=f.old.limits(started, PROBE_LIMIT),
        ),
    )
    print("terminal", sha(f.PROBE), accepted, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Supply primary and supplemental transfer audit hashes")
    begin = perf_counter()
    with job(0.78) as owner:
        trial(owner, *sys.argv[1:], begin)
