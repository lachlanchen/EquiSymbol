"""One read of the held prompts. Preserve the first trajectory even when it loses."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from safetensors.torch import load_file
from equisymbol.calculation_paths import runtime
from equisymbol.answer_runs.tape import rotary
from equisymbol.written_numbers.forms import Form, Writer
from equisymbol.phrase_ink import restore
from research.written_numbers import emit as old, study as prior
from research.written_numbers.emit import commit
from . import study as s, observe, panel
from .study import c

INK = "paths.zip"
REPLIES = "paths.gz"
CODE = [
    *old.CODE,
    *observe.CODE,
    s.R / "emit.py",
    prior.path("work"),
    "tests/test_calculation_paths.py",
]


def groups(plans):
    take = []
    for i in sorted(
        (j for j, v in enumerate(plans) if v is not None),
        key=lambda j: len(plans[j].line),
    ):
        if len(take) >= 8 or (len(take) + 1) * len(plans[i].line) > 1408:
            if take:
                yield take
            take = []
        take.append(i)
    if take:
        yield take


def questions(tape, doc):
    form = Form(tape, "work")
    with ZipFile(s.file(doc, observe.SHOTS)) as z:
        for i, row in enumerate(s.rows(doc, observe.OBSERVED)):
            link = row["view"]
            req = dict(
                key=row["key"],
                ordinal=i,
                view=link,
                paths=[],
                choice=None,
                ordinary=None,
            )
            if link:
                marks = tape.observed(panel.contents(z, link, "eqr"))
                p = form.plan(marks) if marks else None
                if p and p.within:
                    yield (
                        dict(req, status="read", input=len(p.line), blocked=p.unknown),
                        p,
                    )
                    continue
                reason = "long" if marks else "blank"
            else:
                reason = row["status"]
                assert reason != "read"
            yield dict(req, status=reason), None


def add(stats, record):
    stats.update(issued=1, decisions=len(record["trace"]), marks=len(record["actions"]))
    stats[record["stop"]] += 1


@torch.inference_mode()
def main(pin):
    t, b = s.begin("emit", *CODE, c.check(s.path("observe"), pin), gpu=True)
    doc = s.read("observe", pin)
    trained = prior.read("work", s.WEIGHT)
    assert trained["course"] == s.COURSE
    tape = old.course.previous.tapes()
    rows, cases = map(list, zip(*questions(tape, doc), strict=True))
    assert len(rows) == s.COUNT
    plan = list(groups(cases))
    total = sum(map(len, plan))
    assert sorted(sum(plan, [])) == [i for i, v in enumerate(cases) if v]
    board = old.preflight.earlier.s.earlier.energy.energy()
    began = perf_counter()
    net = rotary(restore.restore(tape.abc, seed=prior.SEED))
    assert (
        net.count() == trained["params"]
        and old.preflight.frozen(net) == trained["body"]
    )
    assert old.course.learn.signature(net) == trained["initial"]
    path = prior.file(trained, "work.safetensors")
    assert c.sha(path) == trained["weights"]
    net.load_delta(load_file(str(path)))
    net.enable(True)
    model = Writer(tape, net.eval())
    assert old.course.learn.signature(net) == trained["terminal"]
    torch.cuda.synchronize()
    load = perf_counter() - began
    print("loaded", s.COUNT, len(plan), total, round(load, 2), flush=True)
    seen = set()
    timers = {}
    stats = {"ordinary": Counter(), "paths": Counter()}

    def write(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for run in ("ordinary", "paths"):
                start = perf_counter()
                for j, take in enumerate(plan):
                    blocks = [cases[i] for i in take]
                    if run == "ordinary":
                        for i, answer in zip(take, model.write(blocks), strict=True):
                            a = commit(z, seen, answer)
                            rows[i]["ordinary"] = a
                            add(stats[run], a)
                    else:
                        current = runtime.write_many(
                            net, tape, model.branches, blocks, take
                        )
                        for i, (replies, vote) in zip(take, current, strict=True):
                            assert len(replies) == runtime.SLOTS
                            for reply in replies:
                                a = commit(z, seen, reply)
                                rows[i]["paths"].append(a)
                                add(stats[run], a)
                            rows[i]["choice"] = vote
                    if j % 12 == 0:
                        print(
                            run,
                            j + 1,
                            len(plan),
                            stats[run]["issued"],
                            round(perf_counter() - start, 2),
                            flush=True,
                        )
                torch.cuda.synchronize()
                timers[run] = perf_counter() - start

    files = {INK: c.install(s.W / INK, write)}
    assert (
        stats["ordinary"]["issued"] == total
        and stats["paths"]["issued"] == total * runtime.SLOTS
    )
    assert (
        old.course.learn.signature(net) == trained["terminal"]
        and old.preflight.frozen(net) == trained["body"]
    )
    files[REPLIES] = c.rows(s.W / REPLIES, rows)
    print(timers, stats, flush=True)
    s.finish(
        "emit",
        t,
        b,
        board=board,
        panel=doc["panel"],
        observe=pin,
        model=s.WEIGHT,
        weights=trained["weights"],
        files=files,
        members=len(seen),
        requests=len(rows),
        groups=len(plan),
        eligible=total,
        stats=stats,
        missing=Counter(r["status"] for r in rows if not r["paths"]),
        load=load,
        seconds=timers,
        seed=runtime.SEED,
        top=runtime.TOP,
        temperature=runtime.TEMP,
        slots=runtime.SLOTS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
