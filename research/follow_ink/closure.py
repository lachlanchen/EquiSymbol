"""Replay every mark, stop, page address and attention distribution before grading."""

from collections import Counter
from itertools import zip_longest
from zipfile import ZipFile
import sys

import numpy as np
from research.visual_dialogue.responses import replay
from . import generate as g
from .study import R, W, ARMS, c, receipt, publish, start


def recheck(arm, pin, weights, projection):
    key = "replies/" + arm
    info = receipt(key, pin)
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


def attention(file, meta):
    off = meta["offset"]
    steps, n = meta["shape"]
    file.seek(off)
    raw = file.read(steps * n * 4)
    if len(raw) != steps * n * 4 or c.digest(raw) != meta["sha256"]:
        raise ValueError("Visual evidence bytes changed")
    x = np.frombuffer(raw, dtype="<f4").reshape(steps, n)
    if (
        not np.isfinite(x).all()
        or x.min() < 0
        or not np.allclose(x.sum(-1), 1.0, atol=2e-6, rtol=0)
    ):
        raise ArithmeticError("Not a distribution over the original page")
    return x


def reconstruct(arm, meta, rows):
    folder = W / "replies" / arm
    f = meta["files"]
    answers = iter(c.consume(folder / g.FILES[0], f[g.FILES[0]]))
    times = c.consume(folder / g.FILES[1], f[g.FILES[1]])
    seen = set()
    stops = Counter()
    decisions = n = 0
    paths = 0
    with ZipFile(folder / g.FILES[2]) as archive, (folder / g.FILES[3]).open(
        "rb"
    ) as file:
        for number, (group, step) in enumerate(
            zip_longest(g.batches(arm, rows), times)
        ):
            v, items = group
            batch = 0
            for item in items:
                x = next(answers)
                ident = g.identity(item, v, number)
                if any(x[k] != val for k, val in ident.items()):
                    raise ValueError("Changed prompt or response order")
                observed = replay(archive, x, seen)
                length = len(observed.feedback)
                stops[observed.stop] += 1
                if arm != "public":
                    data = x["trace"]
                    tiles = item["variants"][v]["planes"][0]["n"]
                    if data["offset"] != file.tell() or data["shape"] != [
                        length,
                        tiles,
                    ]:
                        raise ValueError("Missing or repeated decision")
                    attention(file, data)
                    paths += length
                elif x["trace"] is not None:
                    raise ValueError("Unexpected baseline trace")
                n += 1
                batch += length
            if (step["batch"], step["view"], step["decisions"], step["count"]) != (
                number,
                v,
                batch,
                len(items),
            ):
                raise ValueError("Different measured batch")
            decisions += batch
        if (
            file.read(1)
            or next(answers, None) is not None
            or sorted(archive.namelist()) != sorted(k + ".eqg" for k in seen)
        ):
            raise ValueError("Trailing evidence or incomplete reconstruction")
    if (n, decisions, stops) != (
        meta["totals"]["count"],
        meta["totals"]["decisions"],
        meta["totals"]["stops"],
    ):
        raise ArithmeticError("Decision totals changed")
    return dict(
        requests=n,
        decisions=decisions,
        stops=stops,
        unique_packets=len(seen),
        maps=paths,
    )


def close(a, b, *pins):
    tick = start("freeze")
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
    publish(
        "freeze",
        dict(
            bindings=g.bound() | c.pins((R / "closure.py",)),
            weights=weights,
            projection=projection,
            sources=bank.meta["sources"],
            responses=all_pins,
            verified=verified,
        ),
        tick,
    )


def authenticated(pin):
    seal = receipt("freeze", pin)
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
            seal["verified"][arm]["requests"] != len(bank.rows) * len(g.views(arm))
            or data["totals"]["count"] != seal["verified"][arm]["requests"]
        ):
            raise ValueError("Partial panel")
    return bank, confirmations


if __name__ == "__main__":
    close(*sys.argv[1:])
