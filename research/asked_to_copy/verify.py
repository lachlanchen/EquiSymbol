"""Recover all questions, inputs, autonomous decisions and finished or interrupted outputs."""

from collections import Counter
from itertools import zip_longest
import math
import sys
from zipfile import ZipFile

import torch
from research.follow_ink import project, closure
from . import emit
from .study import R, D, ARMS, FILES, CONDITIONS, c, earlier, start, read, seal, inputs


def verify(info):
    if set(info["files"]) != set(FILES):
        raise ValueError("Missing emissions")
    for k, p in info["files"].items():
        c.check(D / k, p)


def records(info):
    return c.consume(D / FILES[0], info["files"][FILES[0]])


def run(pin):
    tick = start("freeze")
    info = read("emit", pin)
    verify(info)
    docs, _, controls, frozen = inputs(info["closure"])
    if info["weights"] != earlier.receipt("write", frozen["weights"][0])["weights"]:
        raise ValueError("Writer differs from the page fit")
    seen = set()
    visits = set()
    stops = Counter()
    count = 0
    torch.set_num_threads(1)
    proc = project.processor()
    calls = emit.turns(docs, proc, controls)
    with ZipFile(D / FILES[1]) as z, (D / FILES[2]).open("rb") as f:
        for r, (m, task) in zip_longest(records(info), calls):
            index = (m["row"], m["arm"], m["view"])
            if index in visits or any(r[k] != x for k, x in m.items()):
                raise ValueError("Changed or repeated request")
            visits.add(index)
            answer = emit.responses.replay(z, r, seen)
            n = len(answer.feedback)
            stops[answer.stop] += 1
            count += n
            if not (0 < r["seconds"] and math.isfinite(r["seconds"])):
                raise ArithmeticError("Invalid duration")
            p = r["trace"]
            if m["arm"].startswith("write"):
                if p["offset"] != f.tell() or p["shape"] != [n, task.planes[0].length]:
                    raise ValueError("Incorrect visual decision addresses")
                closure.attention(f, p)
            elif p is not None:
                raise ValueError("Base model has no learned attention update")
            if len(visits) % 200 == 0:
                print("verified", len(visits), flush=True)
        if f.read(1) or sorted(z.namelist()) != sorted(k + ".eqg" for k in seen):
            raise ValueError("Trailing evidence")
    if visits != {
        (i, a, v) for i in range(len(controls)) for a in ARMS for v in CONDITIONS
    }:
        raise ValueError("Missing factor or passage")
    if (
        len(visits) != info["total"]
        or stops != info["stops"]
        or count != info["decisions"]
        or len(seen) != info["packets"]
    ):
        raise ValueError("Inconsistent totals")
    seal(
        "freeze",
        tick,
        dict(
            emit=pin,
            closure=info["closure"],
            verified=len(visits),
            stops=stops,
            decisions=count,
            packets=len(seen),
        ),
        [R / "verify.py", R / "emit.py", earlier.R / "closure.py"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
