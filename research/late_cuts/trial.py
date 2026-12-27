"""Measure implementation choices on 32 training views before fixing the test."""

from time import perf_counter
import sys
import torch
from equisymbol.late_cuts import Reader
from . import study as a, profile
from .study import s, c


def main(pin):
    t, b = a.begin(
        "trial",
        a.R / "trial.py",
        a.R / "profile.py",
        a.SPEED,
        a.path("profile"),
        gpu=True,
    )
    record = a.check("profile", pin)
    net, d = a.load(record["whole"])
    frames = profile.pictures(d)
    assert [k for _, k in frames] == record["images"]
    before = s.energy()
    net.read(frames[0][0])
    results = {}
    init = {}
    systems = {"base": net}
    for graph in [False, True]:
        k = "plan" if graph else "overlap"
        start = perf_counter()
        systems[k] = Reader(net, graph=graph)
        torch.cuda.synchronize()
        init[k] = perf_counter() - start
    archive = {}
    for k, v in systems.items():
        v.read(frames[0][0])
        values = [v.read(page).record() for page, _ in frames]
        if k == "base":
            assert [
                c.digest(c.orjson.dumps([key, r]))
                for (_, key), r in zip(frames, values, strict=True)
            ] == record["records"]
            archive = values
        same = sum(
            c.orjson.dumps(u) == c.orjson.dumps(v)
            for u, v in zip(values, archive, strict=True)
        )
        equivalent = sum(
            u["eqg"] == v["eqg"] and u["png"] == v["png"] and u["status"] == v["status"]
            for u, v in zip(values, archive, strict=True)
        )
        drift = max(
            abs((u["score"] or 0) - (v["score"] or 0))
            for u, v in zip(values, archive, strict=True)
        )
        results[k] = dict(exact=same, pictures=equivalent, peak=drift, times=[])
    keys = list(systems)
    for i in range(3):
        for k in keys[i:] + keys[:i]:
            elapsed, out = profile.measure(systems[k].read, frames)
            if k == "base":
                assert out == record["records"]
            results[k]["times"].append(elapsed)
    print(results, flush=True)
    a.release(
        "trial",
        t,
        b,
        profile=pin,
        systems=results,
        setup=init,
        device=s.measure(before),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
