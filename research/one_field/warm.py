"""Measure the original scan comparator on repeated warm calls. No answer bank access."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path
import sys
import os
import torch
from research.document_reading import larger as large, enroll as e
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from . import common as c, metrics

OUT = c.PUBLIC / "warm.json"
RULE = "6017197469749e2492739f35c6b874d28c2af0bab2408cf99085ba02fb621db6"
LEDGER = c.PRIVATE / "control.gz"
CODES = tuple(
    str(Path(file).resolve().relative_to(Path.cwd()))
    for file in (__file__, metrics.__file__, large.__file__)
)


def cases(control, requests):
    if not __debug__ or not control or sha(large.OUT) != control or sha(c.PUBLIC / "timing.md") != RULE:
        raise ValueError("Fixed comparator required")
    old = large.verify(control, requests)
    h, items = large.signed(requests)
    calls = [r for r in items if r["view"] == "image"]
    first = [r for r in old if r["view"] == "image"]
    assert len(calls) == len(first) == e.PANELS
    assert [v["timing"] for v in calls] == list(range(e.PANELS))
    b = dict(
        **c.bind(c.RULE, *CODES),
        timing=RULE,
        control=control,
        requests=requests,
        roster=h["binding"]["originals"],
        model=h["binding"]["model"],
    )
    return b, calls, first


def summarize(calls, first, answers, proc, stops):
    assert len(answers) == 4 * e.PANELS
    ns = []
    frozen = {}
    counts = []
    for s in range(4):
        current = answers[s * e.PANELS : (s + 1) * e.PANELS]
        same, stable, stop = 0, 0, 0
        for i, (v, u, r) in enumerate(zip(calls, first, current, strict=True)):
            replay = large.raw.decode(proc, r["ids"], stops)
            assert r == {**v, **replay, "ns": r["ns"], "pass": s}
            assert r["ns"] > 0 and u["id"] == v["id"]
            keys = ("ids", "text", "stop")
            outcome = tuple(r[k] for k in keys)
            same += outcome == tuple(u[k] for k in keys)
            stop += r["stop"] == "eos"
            if s:
                stable += frozen.setdefault(i, outcome) == outcome
        ns.append([v["ns"] for v in current])
        counts.append(dict(equal_to_original=same, equal_to_warm=stable if s else None, eos=stop))
    return dict(
        calls=len(answers),
        matches=counts,
        repeatable=all(x["equal_to_warm"] == e.PANELS for x in counts[1:]),
        warmup=metrics.latency(ns[:1]),
        timed=metrics.latency(ns[1:]),
    )


def saved(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require warm call receipt")
    info = read(OUT)
    b = info["bindings"]
    bound, calls, first = cases(b["control"], b["requests"])
    assert bound == b and info["complete"] and info["parameters"] == read(large.OUT)["parameters"]
    rows = list(load_rows(LEDGER, info["answers"]))
    assert info["timing"] == summarize(
        calls, first, rows, large.q.processor(), info["parameters"]["stops"]
    )
    return info, rows


@torch.inference_mode()
def main(control, requests):
    os.umask(0o077)
    _, t = c.setup([OUT, LEDGER], cpu=False)
    b, calls, first = cases(control, requests)
    rows, images = e.originals(b["roster"])
    assert [x["index"] for x in e.selected(rows)] == [x["index"] for x in calls]
    assert large.q.release.verified()["model.safetensors"]["sha256"] == b["model"]
    with large.job(0.79) as run:
        assert run.world == 1
        power = [large.energy(run.gpus)]
        tic = perf_counter()
        proc = large.q.processor()
        model, params = large.raw.restore(proc, run.device)
        torch.cuda.synchronize(run.device)
        load = perf_counter() - tic
        assert params == read(large.OUT)["parameters"]
        power.append(large.energy(run.gpus))
        outputs = []
        for sweep in range(4):
            for j, v in enumerate(calls, 1):
                src = rows[v["index"]]
                reply, ns = large.raw.measure(
                    model,
                    proc,
                    run.device,
                    params["stops"],
                    v,
                    large.package(src),
                    images[src["page"]],
                    True,
                )
                outputs.append({**v, **reply, "ns": ns, "pass": sweep})
                if j % 64 == 0:
                    print("image clock", sweep, j, c.device_cost(t, 5400)["allocated"], flush=True)
            power.append(large.energy(run.gpus))
        summary = summarize(calls, first, outputs, proc, params["stops"])
        stamp = save_rows(LEDGER, outputs)
        assert list(load_rows(LEDGER, stamp)) == outputs
        write(
            OUT,
            dict(
                bindings=b,
                answers=stamp,
                parameters=params,
                timing=summary,
                load=load,
                energy=power,
                cost=c.device_cost(t, 5400),
                complete=True,
            ),
        )
        print("terminal scan comparator", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
