"""Close the measured files before any comparison with earlier answers."""

from collections import defaultdict
import gc
from time import perf_counter
from zipfile import ZipFile
import sys
import torch

from radial.ilm.tokens import lexicon
from research.ink_span import clock, panels, read
from research.late_cuts.collect import add
from . import study as a
from .study import c, s, w, u
from .calibrate import prepare, memory


def single(name, model, page):
    torch.cuda.synchronize()
    tic = perf_counter()
    if name == "concurrent":
        out = model.read(page)
        route = {"route": "concurrent"}
    else:
        out, route = model.read_details(page)
    torch.cuda.synchronize()
    return perf_counter() - tic, out, route


def execute(state, net, data, archive, meta, questions, warm):
    cut = data["threshold"]
    assert len(data["calibration"]) == 256 and cut >= data["peak"] and cut >= 0.125
    models, setup = prepare(net, cut, False)
    assert tuple(models) == a.ARM
    warmup = {}
    frame = panels.photo(archive, warm)
    for k, model in models.items():
        warmup[k] = single(k, model, frame)[0]
    totals = defaultdict(list)
    board = defaultdict(list)
    order = []
    records = []
    for j in range(3):
        for k in a.ARM[j:] + a.ARM[:j]:
            calls = []
            order.append(k)
            meter = s.energy()
            for event in questions:
                page = panels.photo(archive, event["source"])
                dt, out, route = single(k, models[k], page)
                calls.append((event, out, route, dt))
            board[k].append(s.measure(meter))
            totals[k].append(sum(x[-1] for x in calls))
            print(state, j, k, totals[k][-1], flush=True)
            records.extend((k, j, *r) for r in calls)
    shot = memory(net, models)
    for field in ("original", "additional"):
        assert shot[field] == data["memory"][field]
    folder = a.W / state
    folder.mkdir(mode=0o700)
    names = set()
    saved = []
    status = []

    def row(k, event, out, route, dt):
        add(bank, names, out)
        return dict(arm=k, event=event, reply=out.record(), trace=route, seconds=dt)

    with ZipFile(folder / "responses.zip", "x") as bank:
        for k, j, event, out, route, dt in records:
            saved.append(row(k, event, out, route, dt) | dict(cycle=j))
        assert len(saved) == 1152
        timed = c.rows(folder / "times.gz", saved)
        energies = {}
        for k in a.ARM:
            meter = s.energy()
            for event in read.sequence(panels.sheets(meta)):
                page = panels.photo(archive, event["source"])
                dt, out, route = single(k, models[k], page)
                status.append(row(k, event, out, route, dt))
            energies[k] = s.measure(meter)
            print(state, k, len(status), "verified requests collected", flush=True)
        assert len(status) == 9900
        test = c.rows(folder / "checks.gz", status)
    return dict(
        threshold=cut,
        setup=setup,
        first=warmup,
        allocated=shot,
        trace=order,
        elapsed=totals,
        meters=board,
        full_meter=energies,
        files={
            "times.gz": timed,
            "checks.gz": test,
            "responses.zip": c.sha(folder / "responses.zip"),
        },
        assets=len(names),
        clock=len(saved),
        checks=len(status),
    )


@torch.inference_mode()
def main(calibration, recount):
    t, b = a.begin(
        "calls",
        a.path("calibration"),
        a.R / "calibrate.py",
        a.R / "calls.py",
        a.previous.R / "collect.py",
        u.path("recount"),
        s.file("panels"),
        *(s.R / k for k in ["panels.py", "read.py", "clock.py"]),
        gpu=True,
    )
    assert u.read("recount", recount)["verified"]
    data = a.read("calibration", calibration)
    allfits = a.states(data["transfer"])
    assert data["states"] == {k: v["state"] for k, v in allfits.items()}
    meta = s.load("panels", w.SPLIT[0])
    selection, warm = clock.sample(meta)
    assert (
        len(selection) == 128 and len({r["source"] for r in selection} | {warm}) == 129
    )
    lexicon()
    results = {}
    with ZipFile(c.check(panels.PHOTOS, meta["archive"])) as archive:
        for state in a.STATE:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            meter = s.energy()
            tic = perf_counter()
            model = a.restore(state, allfits)
            torch.cuda.synchronize()
            delay = perf_counter() - tic
            out = execute(
                state, model, data["results"][state], archive, meta, selection, warm
            )
            results[state] = out | dict(restore=delay, device=s.measure(meter))
            del model
    a.emit(
        "calls",
        t,
        b,
        calibration=calibration,
        recount=recount,
        reader=data["states"],
        roster=w.SPLIT[0],
        warm=warm,
        observations=results,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
