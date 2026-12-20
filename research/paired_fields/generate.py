"""Issue whole, unforced answers before opening the test addresses."""

from collections import Counter
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

from safetensors.torch import load_file

from equisymbol.visual_dialogue import network, surface
from research.visual_dialogue import responses as r, learn
from research.follow_ink import machine
from . import fit, project, freeze
from .study import R, E, W, ARMS, FITS, LIMIT, c, read, begin, close, plan

FILES = ("answers.jsonl.gz", "clock.jsonl.gz", "glyphs.zip")


def matched(answer, match):
    data = []
    for arm, pin in zip(FITS, (answer, match), strict=True):
        info = read(arm, pin)
        c.check(E / (arm + ".jsonl.gz"), info["ledger"])
        c.check(fit.weights(arm), info["weights"])
        if info["arm"] != arm or info["bindings"] != freeze.bound():
            raise ValueError("Changed fit")
        data.append(info)
    a, b = data
    if a["weights"] == b["weights"] or any(
        a[k] != b[k]
        for k in ("parameters", "initial", "prefix", "projection", "bindings")
    ):
        raise ValueError("Comparison is not paired")
    pre = read("prefix", a["prefix"])
    if pre["projection"] != a["projection"] or pre["initial"] != a["initial"]:
        raise ValueError("Changed frozen prefix")
    return data


def bound():
    return plan(
        *machine.FILES,
        R / "generate.py",
        R / "fit.py",
        R / "freeze.py",
        c.R / "responses.py",
    )


def restore(trunk, arm, meta):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "public":
        return None
    branch = arm
    state = load_file(fit.weights(branch))
    if learn.digest(state) != meta[FITS.index(branch)]["final"]:
        raise ValueError("Wrong learned state")
    model = network.Update(trunk, rank=8)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(trunk.device)


def batches(rows):
    def width(r):
        return len(r["student"]["ids"])

    group = []
    for row in sorted(rows, key=width):
        if width(row) > 3072:
            raise ValueError("Outside the full question budget")
        if len(group) == 16 or (len(group) + 1) * width(row) > 4096:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def identity(row, number):
    rec = row["student"]
    return dict(
        batch=number,
        limit=LIMIT,
        prefix=len(rec["ids"]),
        input_sha256=c.digest(c.orjson.dumps(rec, option=c.orjson.OPT_SORT_KEYS)),
        **{k: row[k] for k in ("row", "key", "view", "lang", "topic")},
    )


def produce(trunk, arm, model, bank, d):
    answers = []
    clock = []
    seen = set()
    surface.partner()
    t0 = machine.now()
    with ZipFile(d / FILES[2], "x") as archive:
        for number, items in enumerate(batches(bank.rows)):
            before = machine.now()
            reqs = [bank.prompt(r["student"]) for r in items]
            t = machine.now()
            emitted = network.generate(trunk, reqs, model, limit=LIMIT)
            done = machine.now()
            lengths = [len(answer.feedback) for answer in emitted]
            for row, answer in zip(items, emitted, strict=True):
                answers.append(
                    dict(**identity(row, number), **r.archive(archive, seen, answer))
                )
            last = machine.now()
            clock.append(
                dict(
                    batch=number,
                    count=len(items),
                    decisions=sum(lengths),
                    longest=max(lengths),
                    packed=len(items) * max(len(q.ids) for q in reqs),
                    prepare_s=t - before,
                    write_s=done - t,
                    archive_s=last - done,
                )
            )
            if number % 32 == 0:
                print(
                    "read", arm, number, len(answers), round(last - t0, 2), flush=True
                )
    if len(answers) != len(bank.rows):
        raise ArithmeticError("Missing replies")
    stats = dict(
        count=len(answers),
        decisions=sum(x["decisions"] for x in clock),
        generation_s=sum(x["write_s"] for x in clock),
        batches=len(clock),
        stops=Counter(x["record"]["stop"] for x in answers),
    )
    c.rows(d / FILES[0], answers)
    c.rows(d / FILES[1], clock)
    return stats


def run(arm, answer, match):
    name = "replies/" + arm
    tick = begin(name, budget=20)
    meta = matched(answer, match)
    out = W / name
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        bindings=bound(),
        arm=arm,
        weights=[answer, match],
        projection=meta[0]["projection"],
        hardware={},
    )
    with TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp) / "outputs"
        d.mkdir()
        with project.Bank(data["projection"], "panel") as bank, machine.restore(
            data["hardware"]
        ) as trunk:
            model = restore(trunk, arm, meta)
            data["totals"] = produce(trunk, arm, model, bank, d)
        data["files"] = {k: c.sha(d / k) for k in FILES}
        d.rename(out)
    close(name, tick, **data)


if __name__ == "__main__":
    run(*sys.argv[1:])
