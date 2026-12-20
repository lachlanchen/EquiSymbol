"""Authenticate the source, chosen visual rectangle and returned pixels. No reference access."""

from contextlib import ExitStack
from itertools import zip_longest
from zipfile import ZipFile
import sys

import numpy as np
import torch

from research.follow_ink import project, closure, generate
from . import read
from .study import R, E, previous, receipt, start, publish, c, ARMS, VIEWS, PANELS


def bind(info):
    if set(info["files"]) != set(read.FILES):
        raise ValueError("Missing raw record")
    for name, pin in info["files"].items():
        c.check(read.ROOT / name, pin)
    fit = receipt("fit", info["fit"])
    read.heads(fit, "cpu")
    return fit


def prior(seal, bank):
    """Collect complete first decision distributions. Validate the original requests."""
    first = {}
    for a in previous.FITS:
        item = previous.receipt("replies/" + a, seal["responses"][a])
        if (
            item["arm"] != a
            or item["projection"] != seal["projection"]
            or item["weights"] != seal["weights"]
        ):
            raise ValueError("Unmatched previous arm")
        d = previous.W / "replies" / a
        f, _, _, maps = generate.FILES
        with c.check(d / maps, item["files"][maps]).open("rb") as fd:
            for r in c.consume(d / f, item["files"][f]):
                i, v = r["row"], r["view"]
                if v not in VIEWS:
                    continue
                sample = generate.identity(bank.rows[i], v, r["batch"])
                if any(r[k] != x for k, x in sample.items()) or (i, v, a) in first:
                    raise ValueError("Changed development control")
                w = closure.attention(fd, r["trace"])[0].copy()
                if len(w) != bank.rows[i]["variants"][v]["planes"][0]["n"]:
                    raise ValueError("Changed attention geometry")
                first[i, v, a] = w
    if len(first) != len(bank.rows) * len(previous.FITS) * len(VIEWS):
        raise ValueError("Missing development control")
    return first


def verify(p, source, shape, z, fd):
    count = shape[0] * shape[1]
    if fd.tell() != p["offset"]:
        raise ValueError("Noncontiguous score matrix")
    b = fd.read(4 * count)
    if len(b) != 4 * count or c.digest(b) != p["weights"]:
        raise ValueError("Changed first-ink probabilities")
    weights = np.frombuffer(b, dtype="<f4").reshape(shape)
    if (
        not np.isfinite(weights).all()
        or weights.min() < 0
        or abs(weights.sum(dtype=np.float64) - 1) > 2e-6
    ):
        raise ValueError("Invalid distribution")
    # Independent integral image. Re-evaluate each near-tied window directly in float64.
    rows, cols = shape
    h, w = min(3, rows), min(7, cols)
    integral = np.pad(weights.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    scores = (
        integral[h:, w:] - integral[h:, :-w] - integral[:-h, w:] + integral[:-h, :-w]
    )
    best = -1.0
    chosen = None
    for y, x in np.argwhere(scores >= scores.max() - 1e-11):
        y, x = int(y), int(x)
        mass = float(weights[y : y + h, x : x + w].sum(dtype=np.float64))
        if mass > best:
            best = mass
            a, b = source.size
            chosen = [
                x * a // cols,
                y * b // rows,
                -(-a * (x + w) // cols),
                -(-b * (y + h) // rows),
            ]
    if p["box"] != chosen or abs(p["mass"] - best) > 1e-12:
        raise ValueError("Returned the wrong visual region")
    raw = z.read(p["png"] + ".png")
    if c.digest(raw) != p["png"] or raw != read.png(source.crop(chosen)):
        raise ValueError("Returned ink differs from source")
    return weights


def records(info):
    f = read.FILES[0]
    return c.consume(read.ROOT / f, info["files"][f])


def run(read_pin, original):
    tick = start("closure")
    torch.set_num_threads(1)
    info = receipt("read", read_pin)
    fit = bind(info)
    seal = previous.receipt("freeze", original)
    panels = read.roster(fit)
    bank = project.Bank(seal["projection"], "panel")
    if seal["sources"] != receipt("sources", fit["sources"])["earlier"]:
        raise ValueError("Control panel mismatch")
    earlier = prior(seal, bank)
    proc = project.processor()
    count = 0
    images = set()
    with ExitStack() as stack:
        f = stack.enter_context((read.ROOT / read.FILES[1]).open("rb"))
        z = stack.enter_context(ZipFile(read.ROOT / read.FILES[2]))
        source = (
            (panel, *r) for panel, _ in PANELS for r in read.turns(panels[panel], proc)
        )
        for (panel, s, im, q), r in zip_longest(source, records(info)):
            if (
                r["panel"] != panel
                or set(r["arms"]) != set(ARMS)
                or any(r[k] != x for k, x in s.items())
            ):
                raise ValueError("Replaced request")
            if panel == "earlier":
                ref = bank.rows[s["row"]]["variants"][s["view"]]
                if (
                    list(q.ids) != ref["ids"]
                    or ref["planes"][0]["rgb"] != s["page"]
                    or (
                        s["view"] == "photo"
                        and s["question"] != ref["planes"][1]["rgb"]
                    )
                ):
                    raise ValueError("Inconsistent source across methods")
            # JSON keys are sorted. The binary matrices follow the writer's ARMS order.
            for arm in ARMS:
                pred = r["arms"][arm]
                verify(pred, im, s["grid"], z, f)
                images.add(pred["png"] + ".png")
            count += 1
            if count % 200 == 0:
                print(count, "verified", flush=True)
        if f.read(1) or len(z.namelist()) != len(images) or set(z.namelist()) != images:
            raise ValueError("Extra or duplicate outputs")
    if (
        count != 1756
        or info["summary"]["requests"] != count
        or len(images) != info["summary"]["distinct_images"]
    ):
        raise ValueError("Missing responses")
    publish(
        "closure",
        dict(
            read=read_pin,
            original=original,
            requests=count,
            controls=len(earlier),
            regions=count * len(ARMS),
            distinct_images=len(images),
        ),
        tick,
        [
            R / "closure.py",
            R / "read.py",
            E / "read.json",
            previous.R / "closure.py",
            previous.R / "generate.py",
            previous.E / "freeze.json",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
