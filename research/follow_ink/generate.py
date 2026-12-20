"""Issue whole, unforced answers before opening the test addresses."""

from collections import Counter
from contextlib import ExitStack
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load_file

from equisymbol.visual_dialogue import lookback, network, surface
from research.visual_dialogue import responses as r, learn
from . import machine, fit, project, freeze
from .study import R, E, W, ARMS, FITS, LIMIT, c, receipt, start, publish

FILES = ("answers.jsonl.gz", "clock.jsonl.gz", "glyphs.zip", "attention.f32")


def matched(write, follow):
    data = []
    for arm, pin in zip(FITS, (write, follow), strict=True):
        info = receipt(arm, pin)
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
    pre = receipt("prefix", a["prefix"])
    if pre["projection"] != a["projection"] or pre["initial"] != a["initial"]:
        raise ValueError("Changed frozen prefix")
    return data


def bound():
    return machine.bound(
        R / "generate.py", R / "fit.py", R / "freeze.py", c.R / "responses.py"
    )


def restore(trunk, arm, meta):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "public":
        return None
    branch = arm.removeprefix("silent-")
    state = load_file(fit.weights(branch))
    if learn.digest(state) != meta[FITS.index(branch)]["final"]:
        raise ValueError("Wrong learned state")
    model = lookback.Update(trunk)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(trunk.device)


def views(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm.startswith("silent-"):
        return ("photo",)
    return ("photo", "exchanged", "typed") + (
        ("instructed", "text") if arm == "public" else ()
    )


def batches(arm, rows):
    for view in views(arm):

        def width(r):
            return len(r["variants"][view]["ids"])

        group = []
        # Width sorting is independent of the answers and identical for each arm.
        for row in sorted(rows, key=width):
            if width(row) > 3072:
                raise ValueError("Question exceeds the source budget")
            if len(group) >= 16 or (len(group) + 1) * width(row) > 4096:
                yield view, group
                group = []
            group.append(row)
        if group:
            yield view, group


def identity(row, view, number):
    rec = row["variants"][view]
    return dict(
        view=view,
        batch=number,
        limit=LIMIT,
        prefix=len(rec["ids"]),
        input_sha256=c.digest(c.orjson.dumps(rec, option=c.orjson.OPT_SORT_KEYS)),
        **{k: row[k] for k in ("row", "id", "key", "lang")},
    )


def record(path, trace):
    if trace is None:
        return None
    if (
        trace.ndim != 2
        or not np.isfinite(trace).all()
        or trace.min() < 0
        or not np.allclose(trace.sum(axis=1), 1.0, atol=2e-6, rtol=0)
    ):
        raise ValueError("Invalid distribution")
    buf = np.asarray(trace, dtype="<f4").tobytes()
    offset = path.tell()
    path.write(buf)
    return dict(offset=offset, shape=list(trace.shape), sha256=c.digest(buf))


def produce(trunk, arm, model, bank, d):
    answers = []
    clock = []
    seen = set()
    surface.partner()
    t0 = machine.now()
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(d / FILES[2], "x"))
        path = stack.enter_context((d / FILES[3]).open("xb"))
        for number, (view, items) in enumerate(batches(arm, bank.rows)):
            before = machine.now()
            reqs = [bank.prompt(r["variants"][view]) for r in items]
            route = (
                None
                if model is None
                else model.observe(reqs, mute=arm.startswith("silent-"))
            )
            t = machine.now()
            emitted = network.generate(trunk, reqs, route, limit=LIMIT)
            done = machine.now()
            lengths = [len(answer.feedback) for answer in emitted]
            maps = route.traces(lengths) if route is not None else [None] * len(items)
            for row, answer, att in zip(items, emitted, maps, strict=True):
                answers.append(
                    {
                        **identity(row, view, number),
                        **r.archive(archive, seen, answer),
                        "trace": record(path, att),
                    }
                )
            last = machine.now()
            clock.append(
                dict(
                    batch=number,
                    view=view,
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
                    "read",
                    arm,
                    number,
                    view,
                    len(answers),
                    round(last - t0, 2),
                    flush=True,
                )
    if len(answers) != len(bank.rows) * len(views(arm)):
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


def run(arm, write, follow):
    name = "replies/" + arm
    tick = start(name, budget=20)
    meta = matched(write, follow)
    out = W / name
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        bindings=bound(),
        arm=arm,
        weights=[write, follow],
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
    publish(name, data, tick)


if __name__ == "__main__":
    run(*sys.argv[1:])
