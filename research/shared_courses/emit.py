"""Collect every held response with a single restore and immutable updates."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from safetensors.torch import load_file
from research.answer_runs import emit as a
from research.phrase_ink import emit as t, learn
from research.written_numbers import emit as d
from . import training, study as s
from .study import c

CODE = [*a.CODE, *d.CODE, *t.BINDINGS, *training.CODE, s.R / "emit.py"]
A = "read"
T = "translate"
D = "calculate"
KEYS = (A, T, D)
T_MODE = "adapted_run"
# Address the rendered requests, whose bindings in turn authenticate the web reader.
CAMERA = "85d01b749e8b9f3eae1a1cd06e6955c2f4dd17e68044c6196300b686edca7cb3"


def number_sources():
    doc = d.s.read("preflight", training.PINS[d.s.NAME])
    items = d.s.read("course", doc["course"])
    return d.s.read("observe", items["observe"])


def read(net, tape, archive):
    raw = a.s.read("camera", CAMERA)
    articles = list(a.units(raw, tape))
    assert len(articles) == raw["inputs"] == 1910
    tasks = list(a.groups(articles))
    input_stats = Counter()
    output = [
        dict(**r, **a.fields(q, input_stats), answer=None) for r, q, _ in articles
    ]
    pen = a.decoder.Writer(tape, net)
    tally = Counter()
    save, seen = t.original.original.packet_sink(archive)
    for j, which in enumerate(tasks):
        pages = a.interval(tape, [articles[i] for i in which])
        answers = pen.batch(pages, "page")
        for i, x in zip(which, a.collect(answers, save, tally), strict=True):
            assert output[i]["answer"] is None
            output[i]["answer"] = x
        if (j + 1) % 32 == 0:
            print(A, j + 1, len(tasks), tally["issued"], flush=True)
    assert all(bool(v["missing"]) == (v["answer"] is None) for v in output)
    return output, dict(tally=tally, packets=len(seen), inputs=input_stats)


def translate(net, tape, archive):
    reader, cases, keys, requests = t.questions()
    save, seen = t.original.original.packet_sink(archive)
    branches = t.write.Branches(tape.abc.paths)
    answers, counts = t.generate(net, tape.abc, branches, reader, keys, T_MODE, save)
    records = [
        dict(index=i, runs=k, answer=u)
        for i, (k, u) in enumerate(zip(keys, answers, strict=True))
    ]
    assert len(records) == 1531
    return records, dict(
        tally=counts, packets=len(seen), requests=len(requests), cases=len(cases)
    )


def calculate(net, tape, archive):
    camera = number_sources()
    cases = list(d.entries(camera, tape))
    assert len(cases) == 1800
    actions = {
        i: max(len(p.line) for p in batch.values())
        for i, (_, batch) in enumerate(cases)
        if batch
    }
    plan = list(d.batches(actions))
    assert sorted(sum(plan, [])) == sorted(actions)
    prefixes = [batch for _, batch in cases]
    rows = [dict(meta, answers={}) for meta, _ in cases]
    writer = d.Writer(tape, net)
    seen = set()
    counts = {}
    for mode in d.MODES:
        counts[mode] = d.writes(archive, writer, mode, prefixes, plan, rows, seen)
        assert counts[mode]["issued"] == len(actions)
    assert all(
        set(r["answers"]) == (set(d.MODES) if r["status"] == "ready" else set())
        for r in rows
    )
    return rows, dict(tally=counts, packets=len(seen), available=len(actions))


def certify(net, fit):
    assert learn.signature(net) == fit["terminal"]
    assert net.count() == fit["params"]
    assert all(q.enabled for q in net.deltas())


@torch.no_grad()
def main(pin):
    clock, b = s.begin(
        "outputs",
        *CODE,
        c.check(s.path("fit"), pin),
        c.check(a.s.path("camera"), CAMERA),
        t.s.old.path("outputs"),
        t.s.old.path("camera"),
        t.s.initial.path("inputs"),
        d.s.path("observe"),
        gpu=True,
    )
    fit = s.read("fit", pin)
    assert fit["base"] == training.restore.WEIGHTS
    tape = a.course.tapes()
    board = a.s.earlier.energy.energy()
    start = perf_counter()
    net = training.rotary(training.restore.restore(tape.abc, seed=fit["seed"]))
    assert learn.signature(net) == fit["initial"]
    net.load_delta(load_file(str(s.file(fit, training.WEIGHTS))))
    net.eval()
    net.enable(True)
    certify(net, fit)
    assert training.prior.frozen(net) == fit["body"]
    torch.cuda.synchronize()
    load = perf_counter() - start
    print("one restore", fit["terminal"], round(load, 2), flush=True)
    files = {}
    trials = {}
    for k, produce in zip(KEYS, (read, translate, calculate), strict=True):
        certify(net, fit)
        start = perf_counter()
        name = k + ".zip"
        rows = []

        def emit(f):
            with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                items, stats = produce(net, tape, archive)
                rows.extend(items)
                trials[k] = stats

        files[name] = c.install(s.W / name, emit)
        other = k + ".gz"
        files[other] = c.rows(s.W / other, rows)
        torch.cuda.synchronize()
        trials[k].update(rows=len(rows), seconds=perf_counter() - start)
        certify(net, fit)
        print(k, trials[k], flush=True)
    assert training.prior.frozen(net) == fit["body"]
    s.finish(
        "outputs",
        clock,
        b,
        board=board,
        fit=pin,
        files=files,
        trials=trials,
        terminal=fit["terminal"],
        load=load,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
