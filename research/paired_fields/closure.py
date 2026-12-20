"""Replay every mark, stop, page address and attention distribution before grading."""

from collections import Counter
from itertools import zip_longest
from zipfile import ZipFile
import sys

from research.visual_dialogue.responses import replay
from . import generate as g
from .study import R, W, ARMS, c, read, close, begin


def recheck(arm, pin, weights, projection):
    key = "replies/" + arm
    info = read(key, pin)
    if (
        info["bindings"] != g.bound()
        or info["arm"] != arm
        or info["weights"] != list(weights)
        or set(info["files"]) != set(g.FILES)
        or info["projection"] != projection
    ):
        raise ValueError("Reply source, weight or implementation changed")
    for name, sha in info["files"].items():
        c.check(W / key / name, sha)
    return info


def reconstruct(arm, meta, rows):
    folder = W / "replies" / arm
    f = meta["files"]
    answers = iter(c.consume(folder / g.FILES[0], f[g.FILES[0]]))
    times = c.consume(folder / g.FILES[1], f[g.FILES[1]])
    seen = set()
    stops = Counter()
    decisions = n = 0
    with ZipFile(folder / g.FILES[2]) as archive:
        for number, (items, step) in enumerate(zip_longest(g.batches(rows), times)):
            sizes = []
            for item in items:
                x = next(answers)
                ident = g.identity(item, number)
                if any(x[k] != val for k, val in ident.items()):
                    raise ValueError("Changed prompt or response order")
                observed = replay(archive, x, seen)
                length = len(observed.feedback)
                stops[observed.stop] += 1
                sizes.append(length)
                n += 1
            packed = len(items) * max(len(q["student"]["ids"]) for q in items)
            if (
                step["batch"],
                step["decisions"],
                step["count"],
                step["longest"],
                step["packed"],
            ) != (number, sum(sizes), len(items), max(sizes), packed):
                raise ValueError("Different measured batch")
            decisions += sum(sizes)
        if next(answers, None) is not None or sorted(archive.namelist()) != sorted(
            k + ".eqg" for k in seen
        ):
            raise ValueError("Trailing evidence or incomplete reconstruction")
    if n != len(rows) or (n, decisions, stops) != (
        meta["totals"]["count"],
        meta["totals"]["decisions"],
        meta["totals"]["stops"],
    ):
        raise ArithmeticError("Totals disagree")
    return dict(requests=n, decisions=decisions, stops=stops, unique_packets=len(seen))


def seal(a, b, *pins):
    tick = begin("freeze")
    weights = [a, b]
    projection = g.matched(a, b)[0]["projection"]
    bank = g.project.Bank(projection, "panel")
    all_pins = dict(zip(ARMS, pins, strict=True))
    sealed = {
        key: recheck(key, pin, weights, projection) for key, pin in all_pins.items()
    }
    verified = {}
    for arm, data in sealed.items():
        verified[arm] = reconstruct(arm, data, bank.rows)
        print(arm, verified[arm], flush=True)
    close(
        "freeze",
        tick,
        **dict(
            bindings=g.bound() | c.pins((R / "closure.py",)),
            weights=weights,
            projection=projection,
            sources=bank.meta["sources"],
            responses=all_pins,
            verified=verified,
        ),
    )


def authenticated(pin):
    seal = read("freeze", pin)
    projection = g.matched(*seal["weights"])[0]["projection"]
    bank = g.project.Bank(projection, "panel")
    if (
        set(seal["responses"]) != set(ARMS)
        or set(seal["verified"]) != set(ARMS)
        or projection != seal["projection"]
        or bank.meta["sources"] != seal["sources"]
    ):
        raise ValueError("Need the full evaluation")
    confirmations = {
        arm: recheck(arm, seal["responses"][arm], seal["weights"], projection)
        for arm in ARMS
    }
    for arm, data in confirmations.items():
        if (
            seal["verified"][arm]["requests"] != len(bank.rows)
            or data["totals"]["count"] != seal["verified"][arm]["requests"]
        ):
            raise ValueError("Partial panel")
    return bank, confirmations


if __name__ == "__main__":
    seal(*sys.argv[1:])
