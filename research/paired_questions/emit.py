"""The two readings share padding. The output switch is applied after the same embedding."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from safetensors.torch import load_file
from equisymbol.phrase_ink import restore
from equisymbol.answer_runs.tape import rotary
from equisymbol.direct_questions.forms import Form, Writer, MODES
from research.question_alphabet import emit as previous, study as old
from research.direct_questions import study as prior, preflight, course
from research.written_numbers.emit import writes, batches
from . import observe, panel, study as s
from .study import c

CODE = [
    *observe.CODE,
    *previous.CODE,
    old.R / "study.py",
    s.R / "emit.py",
    c.check(old.path("check"), s.CHECK),
]
COHORT = ("repeated", "fresh")
REPLIES = "responses.gz"
INK = "drawings.zip"
PAIRS = (("original", "input"), ("output", "both"))


def earlier():
    d = old.read("check", s.CHECK)
    g = old.read("grade", d["grade"])
    z = old.read("emit", g["emit"])
    base, last, checks, cam, _ = previous.links(z["prior"])
    assert base["panel"] == s.OLD and last["weights"] == z["weights"]
    return z, last, checks, cam


def entries(store, camera, tape):
    forms = {k: Form(tape, k) for k in MODES}
    with ZipFile(store.file(camera, observe.SHOTS)) as z:
        for row in store.rows(camera, observe.OBSERVED):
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


def pair(records, old_table, new_table):
    left, right = records
    assert len(left) == len(right) == s.COUNT * 2
    widths = {}
    prefixes = []
    for i, ((q, p), (r, d)) in enumerate(zip(left, right, strict=True)):
        assert (
            all(q[k] == r[k] for k in ("key", "view", "packet", "status"))
            and p.keys() == d.keys()
        )
        if not p:
            prefixes.extend(({}, {}))
            continue
        a = p["ask"]
        u = d["ask"]
        shifted = previous.compare(old_table, new_table, a, u)
        prefixes.extend(({"ask": shifted}, d))
        widths[i] = len(a.line)
    plan = list(batches(widths))
    return prefixes, plan


def adjacent(plan):
    order = [[k for i in ids for k in (2 * i, 2 * i + 1)] for ids in plan]
    if any(len(group) > 40 for group in order):
        raise ValueError("Unexpected group size")
    return order


def describe(store, cam, old_table, new_table):
    variants = (
        list(entries(store, cam, old_table)),
        list(entries(store, cam, new_table)),
    )
    prompts, schedule = pair(variants, old_table, new_table)
    groups = adjacent(schedule)
    width = Counter()
    for group in groups:
        w, d = (max(len(prompts[i]["ask"].line) for i in group[j::2]) for j in (0, 1))
        width["different" if w != d else "same"] += 1
    return variants, prompts, groups, width


@torch.no_grad()
def main(pin):
    clock, b = s.begin("emit", *CODE, c.check(s.path("observe"), pin), gpu=True)
    new_cam = s.read("observe", pin)
    z, last, checks, cam = earlier()
    old_table, new_table = previous.tapes()
    assert previous.alphabet.manifest(old_table, new_table) == z["inventory"]
    sources = {"repeated": (prior, cam), "fresh": (s, new_cam)}
    meter = preflight.earlier.s.earlier.energy.energy()
    now = perf_counter()
    net = rotary(restore.restore(old_table.abc, seed=prior.SEED))
    net.enable(True)
    net.load_delta(load_file(str(prior.file(last, "ask.safetensors"))))
    extension = previous.model.Extension.install(old_table, new_table, net.eval())
    bodies = previous.branches(net, extension)
    assert (
        course.learn.signature(net) == last["terminal"]
        and preflight.frozen(net) == checks["body"]
    )
    torch.cuda.synchronize()
    loaded = perf_counter() - now
    rows = []
    times = {}
    seen = set()

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for cohort, (store, camera) in sources.items():
                fields, prompts, groups, width = describe(
                    store, camera, old_table, new_table
                )
                ctr = times[cohort] = dict(
                    groups=len(groups),
                    old_width=width,
                    attempts=sum(len(g) for g in groups),
                    peak=max(
                        max(len(prompts[i]["ask"].line) for i in g) * len(g)
                        for g in groups
                    ),
                )
                for a, b_ in PAIRS:
                    writer = Writer(
                        new_table if a == "output" else old_table, bodies[b_]
                    )
                    out = [
                        dict(fields[j][i][0], model=name, cohort=cohort, answers={})
                        for i in range(s.COUNT * 2)
                        for j, name in enumerate((a, b_))
                    ]
                    start = perf_counter()
                    count = writes(archive, writer, "ask", prompts, groups, out, seen)
                    torch.cuda.synchronize()
                    assert count["issued"] == ctr["attempts"]
                    ctr[a] = dict(elapsed=perf_counter() - start, counts=count)
                    print(cohort, a, count, flush=True)
                    rows.extend(out)

    files = {INK: c.install(s.W / INK, run)}
    files[REPLIES] = c.rows(s.W / REPLIES, rows)
    assert (
        course.learn.signature(net) == last["terminal"]
        and preflight.frozen(net) == checks["body"]
    )
    assert len(rows) == 16 * s.COUNT
    s.finish(
        "emit",
        clock,
        b,
        board=meter,
        files=files,
        previous=s.CHECK,
        observe=pin,
        panel=new_cam["panel"],
        weights=last["weights"],
        terminal=last["terminal"],
        issued=times,
        load=loaded,
        requested=len(rows),
        members=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
