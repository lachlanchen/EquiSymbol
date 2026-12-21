"""Check the visual decisions using an independent scan over all rectangle edges."""

from __future__ import annotations
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import sys
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink
from radial.ilm.tokens import lexicon
from research.reading_field import study as d, material, mark
from research.reading_field.study import c, model as f
from research.visual_dialogue import responses

from . import bench as b, emit
from .survey import OUT, HERE


@lru_cache(maxsize=96)
def factor(n, k):
    with localcontext() as ctx:
        ctx.prec = 78
        return int((1 + Decimal(4 * n) / (3 * k)).ln() * (2**20))


@lru_cache(maxsize=16)
def windows(h, w):
    # Lexicographically sorted tie order is independent of the probability map.
    def axis(n):
        return np.array(
            [(i, j) for i in range(n) for j in range(i + min(n, 2), n + 1)], np.int64
        )

    rows, cols = axis(h), axis(w)
    x, r = np.tile(cols, (len(rows), 1)).T
    y, s = np.repeat(rows, len(cols), axis=0).T
    k = (r - x) * (s - y)
    ordered = np.lexsort((x - r, x, y, -k))
    table = np.zeros(h * w + 1, np.int64)
    for area in np.unique(k):
        table[area] = factor(h * w, int(area))
    return (x[ordered], y[ordered], r[ordered], s[ordered], table[k[ordered]])


def independently(probability, size):
    f64 = np.asarray(probability, np.float64)
    h, w = f64.shape
    if (
        not (1 <= h * w <= 384)
        or not np.isfinite(f64).all()
        or (f64 < 0).any()
        or abs(f64.sum() - 1) > 1e-12
    ):
        raise ValueError("Invalid normalized distribution")
    fractions = list(map(Fraction.from_float, f64.ravel().tolist()))
    scale = Fraction(2**32, sum(fractions))
    parts = [v * scale for v in fractions]
    weights = list(map(int, parts))
    preference = sorted(range(len(parts)), key=lambda i: (weights[i] - parts[i], i))
    for i in preference[: 2**32 - sum(weights)]:
        weights[i] += 1
    assert sum(weights) == 2**32
    x, y, r, s, F = windows(h, w)
    # Sum suffixes from the lower right corner, then read the four corners.
    a = np.array(weights, np.int64).reshape(h, w)
    V = np.pad(a[::-1, ::-1].cumsum(1).cumsum(0)[::-1, ::-1], ((0, 1), (0, 1)))
    mass = V[y, x] + V[s, r] - V[s, x] - V[y, r]
    scores = F * mass
    winner = int(scores.argmax())
    i, j, m, n = [int(a[winner]) for a in (x, y, r, s)]
    X, Y = size
    score = int(scores[winner])
    return (
        dict(
            box=[X * i // w, Y * j // h, -(-X * m // w), -(-Y * n // h)],
            mass=int(mass[winner]),
            score=score,
            cell_box=[i, j, m, n],
            area=(m - i) * (n - j),
            sites=h * w,
            utility=score / (2**52),
        ),
        len(scores),
        int((scores == score).sum()),
    )


def recover(page, record, z, known):
    candidate, count, ties = independently(record["probability"], page.size)
    assert candidate.items() <= record.items()
    crop = page.crop(record["box"])
    key = record["packet"]
    raw = z.read(key + ".eqg")
    assert c.digest(raw) == key
    image = Carrier.receive(lexicon(), raw)
    assert not image.corrections and len(image.ink) == 1
    assert bool(image.unidentified) == record["unidentified"]
    original = image.ink.cells[0].original()
    assert (
        original.size == crop.size
        and original.tobytes() == crop.convert("RGBA").tobytes()
    )
    assert ink.visual_hash(crop) == record["pixels"]
    known.add(key)
    return crop, count, ties


def verify_source(proc, page, item, row, prev, z, known):
    for k in ("id", "encoded", "index", "rgb"):
        assert row[k] == prev[k] == item[k]
    q = item["question"]
    assert row["question"] == c.digest(q) == prev["question"]
    region = row["arms"]["variable"]["region"]
    b.check_fixed(prev, region)
    crop, n, ties = recover(page, region, z, known)
    for arm, panel in row["arms"].items():
        if arm == "variable":
            views = (f.plane(proc, page, 384), f.plane(proc, crop, 512))
            assert f.shape(views[0]) == np.shape(region["probability"])
        else:
            assert panel["region"] is None
            views = (f.plane(proc, page, {"full1280": 1280, "full2560": 2560}[arm]),)
        request = f.ask(proc, q, *views)
        assert b.base.checksum(request) == panel["request"]
        assert len(request.ids) == panel["prefix"] and panel["grid"] == [
            list(f.shape(x)) for x in views
        ]
        assert panel["output"]["limit"] == 64
        responses.replay(z, panel["output"], known)
        assert 0 < panel["allocated_peak"] <= panel["reserved_peak"] <= 24 * (2**30)
        elapsed = [panel[k] for k in ("prepare_s", "forward_s", "write_s")]
        assert min(elapsed) > 0 and abs(sum(elapsed) - panel["busy_s"]) < 1e-7
    return n, ties


def records(receipt):
    assert set(b.FILES) == set(receipt["files"])
    c.check(b.LOCATION / b.FILES[1], receipt["files"][b.FILES[1]])
    rows = list(c.consume(b.LOCATION / b.FILES[0], receipt["files"][b.FILES[0]]))
    assert len(rows) == d.TEST_COUNT
    assert emit.account(rows, receipt["modes"]) == receipt["stats"]
    return rows


def closed(pin, small):
    current = b.check("emit", pin)
    preview = b.check("preview", current["preview"])
    assert preview["modes"] == current["modes"] and preview["fit"] == current["fit"]
    if not b.binding().items() <= current["bindings"].items():
        raise ValueError("Current implementation differs from the release")
    pins = {"8b": current["original"], "2b": small}
    data, _, inputs, foundation = mark.checked(pins)
    assert data == preview["data"] == current["data"]
    large = d.read("verified-8b", pins["8b"])
    assert large["fit"] == current["fit"]
    rows = records(current)
    return current, inputs, foundation, rows


def run(pin, small):
    from transformers import AutoProcessor

    start = b.start("verified")
    current, inputs, foundation, rows = closed(pin, small)
    root, rev = d.folder("8b")
    assert rev == current["state"]["revision"]
    proc = AutoProcessor.from_pretrained(root, local_files_only=True)
    torch.set_num_threads(1)
    known = set()
    scanned = aliases = total = 0
    with ZipFile(b.LOCATION / b.FILES[1]) as z:
        pairs = zip(
            material.originals(current["data"], "transfer"),
            inputs,
            rows,
            foundation["8b"],
            strict=True,
        )
        for (item, raw), source, row, old in pairs:
            assert item == source
            count, ties = verify_source(
                proc, material.picture(raw), item, row, old, z, known
            )
            total += 1
            scanned += count
            aliases += int(ties > 1)
            if total % 100 == 0:
                print("verified", total, "rectangles", scanned, flush=True)
        assert (
            total == d.TEST_COUNT
            and len(z.namelist()) == len(known) == current["packets"]
        )
        assert {k + ".eqg" for k in known} == set(z.namelist())
    bound = b.binding() | c.pins(
        [
            HERE / "audit.py",
            OUT / "emit.json",
            d.E / "verified-2b.json",
            d.E / "verified-8b.json",
        ]
    )
    b.publish(
        "verified",
        start,
        dict(
            emit=pin,
            fit=current["fit"],
            data=current["data"],
            original=current["original"],
            small=small,
            packets=len(known),
            questions=total,
            arms=len(current["modes"]),
            observations_equal=total,
            calls=total * len(current["modes"]),
            rectangles=scanned,
            tied_maxima=aliases,
        ),
        bound,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
