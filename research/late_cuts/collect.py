"""Collect and close elapsed wall times and real output files before counting gains."""

from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import torch
from pathlib import Path
from equisymbol.late_cuts import Reader
from equisymbol.parallel_ink import Parallel

from radial.ilm.tokens import lexicon
from research.ink_span import clock, panels, read
from . import study as a
from .study import s, c, w


PARALLEL = Path("equisymbol/parallel_ink.py")


def activate(net, arms):
    models = {}
    seconds = {}
    for arm in arms:
        tic = perf_counter()
        if arm in ("concurrent", "joined"):
            models[arm] = Parallel(net, graph=arm == "joined")
        else:
            models[arm] = net if arm == "base" else Reader(net, graph=arm == "plan")
        torch.cuda.synchronize()
        seconds[arm] = perf_counter() - tic
    return models, seconds


def add(saved, items, out):
    for k in ("eqg", "png"):
        blob = getattr(out, k)
        if blob is None:
            continue
        key = c.digest(blob) + "." + k
        if key in items:
            continue
        saved.writestr(ZipInfo(key), blob)
        items.add(key)


def collect(models, raw, bank, work):
    data = []
    items = set()
    with ZipFile(work / "outputs.zip", "x") as save:
        for i, (key, info) in enumerate(raw):
            picture = panels.photo(bank, info["source"])
            torch.cuda.synchronize()
            tic = perf_counter()
            out = models[key].read(picture)
            torch.cuda.synchronize()
            dt = perf_counter() - tic
            add(save, items, out)
            data.append(dict(arm=key, seconds=dt, event=info, reply=out.record()))
            if (i + 1) % 500 == 0:
                print(i + 1, key, "responses", flush=True)
    return dict(
        n=len(data),
        ledger=c.rows(work / "outputs.gz", data),
        png_eqg=c.sha(work / "outputs.zip"),
        assets=len(items),
    )


def inference(models, pages, source):
    def generate():
        for k in models:
            if k == "base":
                continue
            for r in read.sequence(pages):
                yield k, r

    return collect(models, generate(), source, a.W / "test")


def timed(models, selection, warm, archive):
    meters = {}
    seconds = {}
    frame = panels.photo(archive, warm)
    for k, net in models.items():
        torch.cuda.synchronize()
        start = perf_counter()
        net.read(frame)
        torch.cuda.synchronize()
        seconds[k] = perf_counter() - start
    records = []
    ledgers = {}
    trace = []
    names = list(models)
    for j in range(3):
        split = j % len(names)
        for k in names[split:] + names[:split]:
            trace.append(k)
            clocked = []
            calls = []
            counter = s.energy()
            for info in selection:
                requests = panels.photo(archive, info["source"])
                torch.cuda.synchronize()
                tic = perf_counter()
                out = models[k].read(requests)
                torch.cuda.synchronize()
                clocked.append(perf_counter() - tic)
                calls.append((info, out))
            meters.setdefault(k, []).append(s.measure(counter))
            ledgers.setdefault(k, []).append(sum(clocked))
            print("timed", j, k, sum(clocked), flush=True)
            records.extend(
                (j, k, r, v, dt) for (r, v), dt in zip(calls, clocked, strict=True)
            )
    return seconds, ledgers, trace, records, meters


def store(records):
    work = a.W / "timing"
    saved = []
    items = set()
    with ZipFile(work / "outputs.zip", "x") as z:
        for j, k, r, out, elapsed in records:
            add(z, items, out)
            saved.append(
                dict(cycle=j, arm=k, event=r, reply=out.record(), seconds=elapsed)
            )
    return dict(
        n=len(saved),
        ledger=c.rows(work / "outputs.gz", saved),
        png_eqg=c.sha(work / "outputs.zip"),
        assets=len(items),
    )


def main(trial, proof, design):
    chosen = a.check("queued", trial)
    assert a.check("trial", chosen["trial"])["profile"] == chosen["profile"]
    fit = a.check("profile", chosen["profile"])["whole"]
    plan = c.read(a.A / "plan.json", design)
    assert (
        plan["trial"] == trial
        and plan["proof"] == proof
        and plan["code"] == c.sha(a.SPEED)
        and plan["parallel"] == c.sha(PARALLEL)
        and plan["check"] == c.sha(a.R / "check.py")
        and plan["collect"] == c.sha(a.R / "collect.py")
    )
    arms = plan["arms"]
    assert (
        arms[0] == "base"
        and set(arms[1:]) <= {"overlap", "plan", "concurrent", "joined"}
        and plan["primary"] in arms[1:]
    )
    t, b = a.begin(
        "calls",
        a.path("trial"),
        a.path("queued"),
        PARALLEL,
        a.A / "plan.json",
        a.R / "collect.py",
        a.SPEED,
        s.R / "clock.py",
        s.R / "panels.py",
        s.R / "read.py",
        w.path("recount"),
        gpu=True,
    )
    assert w.read("recount", proof)["matched"]
    for field in ("timing", "test"):
        (a.W / field).mkdir(exist_ok=False)
    sheet = s.load("panels", w.SPLIT[0])
    selection, warm = clock.sample(sheet)
    pages = panels.sheets(sheet)
    lexicon()
    with ZipFile(c.check(panels.PHOTOS, sheet["archive"])) as bank:
        energy = s.energy()
        tick = perf_counter()
        net, _ = a.load(fit)
        torch.cuda.synchronize()
        seconds = perf_counter() - tick
        models, init = activate(net, arms)
        hot = s.energy()
        warmup, clocked, order, records, meters = timed(models, selection, warm, bank)
        interval = s.measure(hot)
        costs = store(records)
        checks = inference(models, pages, bank)
        gpu = s.measure(energy)
    a.release(
        "calls",
        t,
        b,
        plan=design,
        trial=trial,
        proof=proof,
        fit=fit,
        restore=seconds,
        setup=init,
        warmup=warmup,
        warm=warm,
        order=order,
        elapsed=clocked,
        meters=meters,
        hot_and_warmup=interval,
        device=gpu,
        measured=costs,
        test=checks,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
