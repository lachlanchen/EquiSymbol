"""Cross the offered input and output glyphs at the same learned update."""

from copy import copy
from dataclasses import replace
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from safetensors.torch import load_file
from equisymbol.answer_runs.tape import rotary, BARRIER
from equisymbol.phrase_ink import restore
from equisymbol.direct_questions.forms import VIEWS, Writer
from equisymbol.full_script import alphabet, model
from research.direct_questions import emit, course, preflight, study as prior
from . import study as s
from .study import c

ARMS = ("original", "input", "output", "both")
CODE = [
    *emit.CODE,
    s.R / "emit.py",
    prior.R / "study.py",
    "equisymbol/full_script/model.py",
    "equisymbol/full_script/alphabet.py",
    "equisymbol/following_ink/model.py",
]
INK = "replies.zip"
REPLIES = "observations.gz"


def shift(line, count, extra):
    """Move only the old input controls. The old output actions retain their IDs."""
    return tuple(k + extra if k >= count else k for k in line)


def links(pin):
    check = prior.read("check", pin)
    grade = prior.read("grade", check["grade"])
    base = prior.read("emit", grade["emit"])
    last = prior.read("ask", base["training"])
    checks = prior.read("preflight", last["preflight"])
    camera = prior.read("observe", base["observe"])
    assert (
        grade["observe"] == base["observe"]
        and base["panel"] == camera["panel"] == grade["panel"]
    )
    return base, last, checks, camera, grade


def tapes():
    old = course.previous.tapes()
    new = alphabet.expand(old)
    assert len(old.ink.names) == 8288 and new.abc.count - old.abc.count == 2106
    assert old.abc.paths == new.abc.paths[: old.abc.count]
    for k, name in enumerate(old.ink.names):
        if k < 2:
            continue
        assert new.ink.names[k] == name
        assert alphabet.pixels(old.ink.picture[k]) == alphabet.pixels(
            new.ink.picture[k]
        )
    return old, new


def compare(old, new, a, b):
    assert a.within == b.within and alphabet.confirm(
        a.marks, b.marks, len(old.ink.names)
    )
    for tape, form in [(old, a), (new, b)]:
        restored = tuple(i for k in form.question for i in tape.abc.paths[k])
        assert restored == tuple(
            i if i != BARRIER else tape.unknown for i in form.marks
        )
    moved = replace(a, line=shift(a.line, old.abc.count, new.abc.count - old.abc.count))
    if a.marks == b.marks:
        assert moved.line == b.line
    return moved


def paired(camera, old, new):
    a = list(emit.entries(camera, old))
    b = list(emit.entries(camera, new))
    assert len(a) == len(b) == s.COUNT * len(VIEWS)
    widths = {}
    moved = []
    for i, ((q, p), (r, d)) in enumerate(zip(a, b, strict=True)):
        assert all(q[k] == r[k] for k in ("key", "view", "packet", "status"))
        assert p.keys() == d.keys()
        x = {}
        if p:
            widths[i] = len(p["ask"].line)
            x["ask"] = compare(old, new, p["ask"], d["ask"])
        moved.append(x)
    schedule = list(emit.batches(widths))
    assert sorted(sum(schedule, [])) == sorted(widths)
    return a, b, moved, schedule


def branches(net, extension):
    reader = copy(extension)
    reader.head = net.head
    return dict(original=net, input=reader, output=extension, both=extension)


@torch.no_grad()
def main(pin):
    t, b = s.begin("emit", *CODE, c.check(prior.path("check"), pin), gpu=True)
    base, last, checks, camera, grade = links(pin)
    old, new = tapes()
    table = alphabet.manifest(old, new)
    a, d, moved, schedule = paired(camera, old, new)
    assert (
        len(schedule) == base["groups"]
        and sum(map(len, schedule)) * 2 == base["trials"]
    )
    now = perf_counter()
    meter = preflight.earlier.s.earlier.energy.energy()
    net = rotary(restore.restore(old.abc, seed=prior.SEED))
    assert restore.WEIGHTS == checks["base"] and preflight.frozen(net) == checks["body"]
    net.enable(True)
    net.load_delta(load_file(str(prior.file(last, "ask.safetensors"))))
    expansion = model.Extension.install(old, new, net.eval())
    assert (
        course.learn.signature(net)
        == last["terminal"]
        == base["modes"]["trained"]["ask"]["state"]
    )
    # Compare every unmodified row including the shifted controls.
    ids = torch.arange(old.abc.width, device=net.output.device)
    target = torch.where(ids >= old.abc.count, ids + table["extra"], ids)
    for before, after in zip(ids.split(256), target.split(256), strict=True):
        assert torch.equal(net.embedding(before), expansion.embedding(after))
    bodies = branches(net, expansion)
    torch.cuda.synchronize()
    loaded = perf_counter() - now
    rows = []
    times = {}
    seen = set()

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for arm in ARMS:
                wide = arm in ("input", "both")
                writer = Writer(new if arm in ("output", "both") else old, bodies[arm])
                records = [
                    dict(q, model=arm, answers={}) for q, p in (d if wide else a)
                ]
                inputs = (
                    moved if arm == "output" else [p for q, p in (d if wide else a)]
                )
                torch.cuda.synchronize()
                start = perf_counter()
                total = emit.writes(z, writer, "ask", inputs, schedule, records, seen)
                torch.cuda.synchronize()
                assert total["issued"] * 2 == base["trials"]
                times[arm] = dict(seconds=perf_counter() - start, counts=total)
                print(arm, total, flush=True)
                rows.extend(records)

    files = {INK: c.install(s.W / INK, run)}
    files[REPLIES] = c.rows(s.W / REPLIES, rows)
    assert (
        course.learn.signature(net) == last["terminal"]
        and preflight.frozen(net) == checks["body"]
    )
    s.finish(
        "emit",
        t,
        b,
        board=meter,
        files=files,
        prior=pin,
        training=base["training"],
        weights=last["weights"],
        reference=grade["emit"],
        inventory=table,
        load=loaded,
        counts=times,
        groups=len(schedule),
        requests=len(rows),
        members=len(seen),
        trials=2 * base["trials"],
        rows_checked=old.abc.width,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
