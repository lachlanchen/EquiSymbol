"""Label-free calibration of the first reading on authenticated training pictures."""

from collections import Counter, defaultdict
import gc
from itertools import islice
import math
import subprocess
import sys
from time import perf_counter

import torch
from equisymbol.rapid_reading import Direct, Recheck, threshold
from equisymbol.parallel_ink import Parallel
from radial.ilm.tokens import lexicon

from research.whole_intervals import course, reserve
from research.late_cuts.check import gap
from . import study as a
from .study import c, s, w, u


def frames(n):
    d = w.read("course", u.SPAN)
    train = w.read("roster", d["roster"])
    data = list(c.consume(reserve.FILE, train["files"][reserve.FILE.name]))
    source = c.consume(course.STORE / "pages.gz", d["files"]["pages.gz"])
    iterator = course.samples(data, defaultdict(Counter))
    views = []
    for raw, link in islice(zip(iterator, source, strict=True), n):
        i, v, page, key = raw[:4]
        assert (link["i"], link["view"], link["source"]) == (i, v, key)
        views.append((page, key))
    assert len(views) == n
    return views


def clock(call, page):
    torch.cuda.synchronize()
    t = perf_counter()
    result = call(page)
    torch.cuda.synchronize()
    return perf_counter() - t, result


def prepare(net, cut, calibration=False):
    models = {}
    init = {}
    for k, ctor in (
        ("concurrent", Parallel),
        ("direct", Direct),
        ("recheck", lambda z: Recheck(z, cut, calibrate=calibration)),
    ):
        torch.cuda.synchronize()
        start = perf_counter()
        models[k] = ctor(net)
        torch.cuda.synchronize()
        init[k] = perf_counter() - start
    return models, init


def memory(net, models):
    def size(module):
        x = [*module.parameters(), *module.buffers()]
        return dict(numbers=sum(p.numel() for p in x), bytes=sum(p.nbytes for p in x))

    return dict(
        original=size(net),
        additional=size(models["recheck"].first),
        allocated=torch.cuda.memory_allocated(),
        peak=torch.cuda.max_memory_allocated(),
        reserved_peak=torch.cuda.max_memory_reserved(),
    )


def compare_records(actual, expected):
    """Compare the same wire format used by the independent held verifier."""

    def wire(x):
        return c.orjson.loads(c.orjson.dumps(x))

    left, right = wire(actual), wire(expected)
    info = gap(left, right)
    info["python_difference"] = sorted(
        k for k in left if actual[k] != expected[k] and left[k] == right[k]
    )
    if not info["same"]:
        fields = sorted(k for k in left if k != "score" and left[k] != right[k])
        raise AssertionError(f"Changed record fields {fields}")
    return info


def verify_probe(net, models, probe):
    energy = s.energy()
    rows = []
    runtimes = defaultdict(float)
    for page, key in probe:
        times = {}
        times["original"], true = clock(net.read, page)
        results = {}
        for k, model in models.items():
            times[k], actual = clock(model.read, page)
            info = compare_records(actual.record(), true.record())
            assert info["same"] and actual.png == true.png and actual.eqg == true.eqg
            results[k] = info
        for k, v in times.items():
            runtimes[k] += v
        rows.append(
            dict(
                source=key,
                times=times,
                record=c.digest(c.orjson.dumps(true.record())),
                checks=results,
            )
        )
    return dict(probe=rows, times=dict(runtimes), meter=s.measure(energy))


def run(name, states, shots):
    torch.cuda.reset_peak_memory_stats()
    energy = s.energy()
    tic = perf_counter()
    net = a.restore(name, states)
    torch.cuda.synchronize()
    restore = perf_counter() - tic
    models, init = prepare(net, 0, True)
    probe = verify_probe(net, models, shots[:32])
    second = models["recheck"]
    readings = []
    ranges = []
    active = s.energy()
    for frame, source in shots:
        dt, (res, trace) = clock(second.read_details, frame)
        assert trace["route"] in ("first", "close", "no_interval", "empty")
        if res.status == "complete":
            assert "bound" in trace
        else:
            assert "bound" not in trace
        assert trace["route"] not in ("first", "close") or "bound" in trace
        ranges.append(trace.get("bound", 0.0))
        readings.append(
            dict(
                source=source,
                trace=trace,
                seconds=dt,
                status=res.status,
                record=c.digest(c.orjson.dumps(res.record())),
            )
        )
    meter = s.measure(active)
    assert len(shots) == len(readings) == 256 and max(ranges) > 0
    cut = threshold(ranges)
    close = sum(
        row["trace"].get("gap", math.inf) is not None
        and row["trace"].get("gap", math.inf) <= cut
        for row in readings
    )
    changed = sum(r["trace"].get("changed", False) for r in readings)
    assert all(r["trace"]["gap"] <= cut for r in readings if r["trace"].get("changed"))
    details = dict(
        threshold=cut,
        peak=max(ranges),
        close=close,
        disagreements=changed,
        memory=memory(net, models),
        restore=restore,
        setup=init,
        checks=probe,
        status=Counter(x["status"] for x in readings),
        calibration=readings,
        meter=meter,
        device=s.measure(energy),
    )
    print(
        name,
        "maximum",
        max(ranges),
        "cut",
        cut,
        "changed",
        changed,
        "recheck",
        close,
        details["status"],
        flush=True,
    )
    return details


@torch.inference_mode()
def main(pin):
    t, b = a.begin(
        "calibration",
        a.R / "calibrate.py",
        a.A / "probe.json",
        a.previous.R / "check.py",
        w.R / "reserve.py",
        w.R / "course.py",
        s.R / "sheets.py",
        gpu=True,
    )
    states = a.states(pin)
    shots = frames(256)
    lexicon()
    records = {}
    for key in a.STATE:
        records[key] = run(key, states, shots)
        gc.collect()
        torch.cuda.empty_cache()
    a.emit(
        "calibration",
        t,
        b,
        states={k: row["state"] for k, row in states.items()},
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[
            0
        ],
        transfer=pin,
        whole=a.b.WHOLE,
        course=u.SPAN,
        n=len(shots),
        results=records,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
