"""Generate unassisted pairs of answers for each question before opening scores."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from safetensors.torch import load_file
from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore
from equisymbol.written_numbers.forms import MODES, VIEWS, Form, Writer
from . import course, fit, observe, panel, preflight, study as s
from .study import c

STAGES = ("frozen", "trained")
REPLIES = "answers.gz"
INK = "answers.zip"
LIMIT = 4096
BATCH = 20
CODE = [*fit.BIND, s.R / "emit.py", s.R / "observe.py", "tests/test_number_reopen.py"]


def batches(jobs):
    # Use the longer of the two prompts to get identical groups in all four arms.
    groups = []
    for i, width in sorted(jobs.items(), key=lambda t: t[1]):
        if groups and ((len(groups) + 1) * width > LIMIT or len(groups) >= BATCH):
            yield groups
            groups = []
        if not 0 < width <= LIMIT:
            raise ValueError("Invalid padded question")
        groups.append(i)
    if groups:
        yield groups


def entries(camera, tape):
    forms = {k: Form(tape, k) for k in MODES}
    with ZipFile(s.file(camera, observe.SHOTS)) as z:
        for row in s.rows(camera, observe.OBSERVED):
            for view, field in (("typed", "typed"), ("picture", "view")):
                key = row[field]
                prefix = {}
                details = dict(key=row["key"], view=view, packet=key)
                if not key:
                    assert view == "picture" and row["status"] != "read"
                    yield dict(**details, status=row["status"]), {}
                    continue
                ink = panel.contents(z, key, "eqr")
                cells = tape.observed(ink)
                if not cells:
                    yield dict(**details, status="blank"), {}
                    continue
                for k, rule in forms.items():
                    prefix[k] = rule.plan(cells)
                assert prefix[MODES[0]].question == prefix[MODES[1]].question
                good = all(p.within for p in prefix.values())
                yield (
                    dict(
                        **details,
                        status="ready" if good else "width",
                        marks=len(cells),
                        blocked=prefix[MODES[0]].unknown,
                        lengths={k: len(p.line) for k, p in prefix.items()},
                    ),
                    (prefix if good else {}),
                )


def commit(z, seen, answer):
    assert answer["mode"] == "run" and len(answer["trace"]) > 0
    payload = answer["packet"]
    key = panel.push(z, seen, payload, "eqr") if payload is not None else None
    record = {k: answer[k] for k in ("text", "actions", "trace", "widths", "stop")}
    # Full precision probabilities and every action survive the JSON round trip.
    return dict(record, output=key)


def writes(z, model, condition, inputs, plan, records, seen):
    counters = Counter()
    for j, ids in enumerate(plan):
        batch = [inputs[i][condition] for i in ids]
        replies = model.write(batch)
        for i, reply in zip(ids, replies, strict=True):
            responses = records[i]["answers"]
            if condition in responses:
                raise ValueError("Second attempt")
            d = responses[condition] = commit(z, seen, reply)
            counters.update(
                issued=1,
                input=len(inputs[i][condition].line),
                decisions=len(d["trace"]),
                marks=len(d["actions"]),
                empty=int(not d["output"]),
            )
            counters[d["stop"]] += 1
        if not (j + 1) % 16:
            print("batch", condition, j + 1, len(plan), counters["issued"], flush=True)
    return counters


@torch.no_grad()
def main(pin):
    last = s.read(MODES[-1], pin)
    earlier = last["previous"]
    t, b = s.begin(
        "emit",
        *CODE,
        c.check(s.path(MODES[0]), earlier),
        c.check(s.path(MODES[-1]), pin),
        gpu=True,
    )
    fits = {MODES[0]: s.read(MODES[0], earlier), MODES[-1]: last}
    checks = s.read("preflight", last["preflight"])
    doc = s.read("course", checks["course"])
    camera = s.read("observe", doc["observe"])
    assert all(
        m["course"] == checks["course"]
        and m["initial"] == checks["initial"]
        and m["preflight"] == last["preflight"]
        for m in fits.values()
    )
    tape = course.previous.tapes()
    cases = list(entries(camera, tape))
    assert len(cases) == 900 * len(VIEWS)
    actions = {
        i: max(len(p.line) for p in batch.values())
        for i, (_, batch) in enumerate(cases)
        if batch
    }
    plan = list(batches(actions))
    assert sorted(sum(plan, [])) == sorted(actions)
    prefixes = [batch for row, batch in cases]
    committed = []
    print(
        "groups", len(plan), "inputs", len(cases), "available", len(actions), flush=True
    )
    meter = preflight.earlier.s.earlier.energy.energy()
    now = perf_counter()
    net = rotary(restore.restore(tape.abc, seed=s.SEED))
    assert checks["base"] == restore.WEIGHTS and net.count() == checks["params"]
    assert (
        course.learn.signature(net) == checks["initial"]
        and preflight.frozen(net) == checks["body"]
    )
    writer = Writer(tape, net.eval())
    loaded = perf_counter() - now
    seen = set()
    cost = {}

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for stage in STAGES:
                net.enable(stage == "trained")
                rows = [dict(meta, model=stage, answers={}) for meta, _ in cases]
                cost[stage] = {}
                for mode in MODES:
                    if stage == "trained":
                        ck = fits[mode]
                        path = s.file(ck, mode + ".safetensors")
                        assert c.sha(path) == ck["weights"]
                        net.load_delta(load_file(str(path)))
                    expected = (
                        fits[mode]["terminal"]
                        if stage == "trained"
                        else checks["initial"]
                    )
                    assert course.learn.signature(net) == expected
                    torch.cuda.synchronize()
                    start = perf_counter()
                    tally = writes(z, writer, mode, prefixes, plan, rows, seen)
                    torch.cuda.synchronize()
                    assert tally["issued"] == len(actions)
                    seconds = perf_counter() - start
                    assert course.learn.signature(net) == expected
                    cost[stage][mode] = dict(
                        state=expected, counts=tally, seconds=seconds
                    )
                    print(stage, mode, round(seconds, 2), tally, flush=True)
                assert all(
                    (
                        set(r["answers"]) == set(MODES)
                        if r["status"] == "ready"
                        else not r["answers"]
                    )
                    for r in rows
                )
                committed.extend(rows)

    files = {INK: c.install(s.W / INK, run)}
    files[REPLIES] = c.rows(s.W / REPLIES, committed)
    assert preflight.frozen(net) == checks["body"]
    s.finish(
        "emit",
        t,
        b,
        board=meter,
        files=files,
        work=pin,
        number=earlier,
        observe=doc["observe"],
        panel=doc["panel"],
        modes=cost,
        load=loaded,
        requested=len(cases) * 4,
        trials=len(actions) * 4,
        missing=Counter(d["status"] for d, x in cases if not x),
        members=len(seen),
        groups=len(plan),
        rows=len(committed),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
