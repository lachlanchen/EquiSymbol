"""Compare a fixed-output KL certificate against restored models on the old pages.

All layers are restored. The released answer archive authenticates each emitted byte.
No keys for correct answers are read here.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import math
import sys
from zipfile import ZipFile

import numpy as np
import orjson
import torch

from equisymbol import number_places as grammar
from equisymbol.decision_radius import boundary, relative
from equisymbol.numerical_vision import MASK, INTERVAL
from equisymbol.window_reader import windows
from . import loss, study as s
from .emit import link
from .study import c

PLAN = "3eeb0234acb900d66bd6fc62ab1a582ac83bfa6b9193a45bbba60edf914d7554"
PROOF = "d1c13d8177d44f88d6105f07b5b92a8a34e017a05c40a128d7ecedd23a30ebeb"
COUNT = 32
GROUPS = ("en", "zh", "switch")
BUDGETS = (1e-4, 1e-3, 1e-2, 0.1)
TOL = 1e-9


class Published:
    def __init__(self, z):
        self.z = z

    def writestr(self, info, value):
        assert self.z.read(info.filename) == value


@dataclass
class PageLaw:
    raw: object
    addresses: np.ndarray
    values: np.ndarray
    routes: np.ndarray
    classes: np.ndarray
    winner: int
    price: np.ndarray
    script: int
    witness: tuple | None
    packet: str | None
    span: int
    drift: float


def expand(output, g, view, places, packet):
    """All active physical addresses, followed by all active numerical routes."""
    parent = output.positive
    kind, views, word, *_ = parent

    def array(t):
        return t.cpu().double().numpy()

    k = np.exp(array(kind[0]))
    w = np.exp(array(views[0]))
    q = len(view.question)
    n = len(view.keys) - q
    intervals = []
    addresses = []
    cuts = windows(n, q)
    assert len(w) == len(word) == len(cuts)
    for i, crop in enumerate(cuts):
        log = array(word[i])
        here = np.flatnonzero(log > MASK / 2)
        start = here // INTERVAL + crop.origin - q
        assert (crop.first <= start).all() and (start < crop.stop).all()
        assert (start + here % INTERVAL < crop.end).all()
        intervals.append(np.exp(log[here]) * k[0] * w[i])
        addresses.append(start * INTERVAL + here % INTERVAL)
    quote = np.concatenate(intervals)
    address = np.concatenate(addresses)
    assert (np.diff(address) > 0).all()
    kinds = grammar.actions([p.value for p in places])
    a = len(places)
    raw = []
    values = []
    for i, (branch, (ix, nums)) in enumerate(zip(parent[3:], kinds, strict=True), 1):
        data = array(branch[0])
        if i >= 4:
            data = data.reshape(grammar.MAXIMUM, grammar.MAXIMUM)[:a, :a].flatten()
        assert np.array_equal(np.flatnonzero(data > MASK / 2), ix)
        raw.append(k[i] * np.exp(data[ix]))
        values.append(nums)
    numeric = np.concatenate(raw)
    table, inverse = np.unique(np.concatenate(values), return_inverse=True)
    pooled = np.bincount(inverse, numeric)
    full = np.concatenate([quote, numeric])
    total = float(full.sum())
    assert abs(total - 1) < 4e-5
    yes = math.exp(-math.log1p(math.exp(-abs(g.evidence))) + min(0.0, g.evidence))

    def normalize(d):
        return np.r_[g.empty, d * (yes / total)]

    routes = normalize(full)
    labels = normalize(np.concatenate([quote, pooled]))
    # Match the production tie rule. Blank loses equality with a proposed answer.
    win = 0 if g.declined else (1 + int(labels[1:].argmax()))
    if g.best.kind == grammar.QUOTED:
        gold = 1 + int(np.searchsorted(address, g.best.slot))
        assert address[gold - 1] == g.best.slot
    else:
        gold = 1 + len(quote) + int(np.searchsorted(table, g.best.value))
        assert int(table[gold - 1 - len(quote)]) == g.best.value
    assert 1 + int(labels[1:].argmax()) == gold
    delta = abs(labels[gold] - g.probability)
    assert delta < 4e-5
    price = np.ones_like(labels)
    price[0] = math.exp(g.cutoff)
    assert win == (0 if labels[gold] < price[0] * labels[0] else gold)
    wit = (int(g.best.kind), int(g.best.slot)) if win else None
    assert bool(packet) == bool(win)
    return PageLaw(
        output,
        address,
        table,
        routes,
        labels,
        win,
        price,
        g.script,
        wit,
        packet,
        len(quote),
        float(delta),
    )


def spread(earlier, now, scene):
    assert np.array_equal(earlier.addresses, now.addresses)
    assert np.array_equal(earlier.values, now.values)
    routes = relative(earlier.routes, now.routes)
    merged = relative(earlier.classes, now.classes)
    native = float(loss.relative(earlier.raw, now.raw, scene.page).item())
    delta = abs(native - routes)
    assert delta < 2e-4 and merged >= -TOL and routes >= merged - TOL, (
        native,
        routes,
        merged,
    )
    return routes, merged, delta


def radius(x):
    b = boundary(x.classes, x.price, winner=x.winner)
    y = x.classes.copy()
    y[[b.winner, b.rival]] = b.tied
    delta = abs(b.nats - relative(x.classes, y))
    assert abs(y[b.rival] * x.price[b.rival] - y[b.winner] * x.price[b.winner]) < TOL
    assert delta < TOL
    return b.nats, delta


def comparison(old, now, scene, limit):
    a, b, e = spread(old, now, scene)
    eligible = old.script == now.script
    if eligible:
        assert np.array_equal(old.price, now.price)
    cert = eligible and b + TOL < limit
    raw = eligible and a + TOL < limit
    same = old.winner == now.winner
    citation = old.witness == now.witness
    ink = old.packet == now.packet
    numeric = same and old.winner > old.span
    assert not (raw or cert) or same
    assert not same or ink
    assert not same or citation or numeric
    return dict(
        routes=a,
        classes=b,
        delta=e,
        changed_script=not eligible,
        same_class=same,
        same_glyphs=ink,
        unchanged_number=numeric,
        changed_evidence=numeric and not citation,
        certificate=cert,
        full_certificate=raw,
        changed_to_decline=bool(not same and not now.winner),
        changed_to_answer=bool(not same and not old.winner),
    )


def inspect(stored, p, q, eyes, bank):
    shared = eyes["incoming"]
    try:
        if p is None or q is None:
            raise ValueError("input")
        page = shared.open(p)
        view = page.observe(shared.question(q)[0])
    except ValueError:
        assert "error" in stored
        return {"failure": stored["error"]}
    assert "error" not in stored
    points, args = shared.fields(view)
    assert bank.mark(points) == stored["points"]
    assert (len(view.question), page.n) == (stored["prompt_length"], stored["length"])
    readings = {}
    for name, eye in eyes.items():
        result = eye.model(*args)
        (raw,) = link.live.forecasts(result, args[-1])
        seen = link.live.interpret(raw, points, view, eye.pen, eye.cuts)
        observed = bank.record(seen.decision, seen.conditional, seen.answer)
        assert orjson.loads(orjson.dumps(observed)) == stored["parts"][name], (
            "reproduction",
            stored["corpus"],
            stored["i"],
            name,
        )
        reply = observed["response"]
        readings[name] = expand(
            result,
            seen.decision,
            view,
            points,
            reply["output"]["packet"] if reply else None,
        )
    old = readings.pop("incoming")
    value, gap = radius(old)
    return dict(
        answers=len(old.classes),
        routes=len(old.routes),
        limit=value,
        attained_error=gap,
        weight_error=max(z.drift for z in [old, *readings.values()]),
        comparisons={
            k: comparison(old, v, args[-1], value) for k, v in readings.items()
        },
    )


def statistics(cases):
    data = [x for x in cases if "failure" not in x]
    meta = dict(
        selected=len(cases),
        used=len(data),
        failures=dict(Counter(x["failure"] for x in cases if "failure" in x)),
    )
    if not data:
        return meta

    def median(z):
        return float(np.median(z))

    results = {}
    for method in s.ARMS[1:]:
        rows = [x["comparisons"][method] for x in data]
        results[method] = dict(
            median_routes=median([x["routes"] for x in rows]),
            median_classes=median([x["classes"] for x in rows]),
            max_factor_error=max(x["delta"] for x in rows),
            **{
                field: sum(int(x[field]) for x in rows)
                for field in rows[0]
                if field not in {"classes", "routes", "delta"}
            },
        )
    return dict(
        **meta,
        paths=sum(x["routes"] for x in data),
        labels=sum(x["answers"] for x in data),
        median_radius=median([x["limit"] for x in data]),
        coverage={str(e): sum(x["limit"] > e + TOL for x in data) for e in BUDGETS},
        max_tie_error=max(x["attained_error"] for x in data),
        max_mass_error=max(x["weight_error"] for x in data),
        comparisons=results,
    )


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "radius",
        c.check(s.A / "stability.md", PLAN),
        c.check(s.path("kernel"), PROOF),
        s.path("check"),
        s.path("result"),
        s.path("freeze"),
        s.path("read"),
        s.path("weights"),
        *link.dependencies(),
        "research/formal/RetainedActions.lean",
        "equisymbol/decision_radius.py",
        "equisymbol/number_places.py",
        "radial/stream_image_pointer.py",
        "equisymbol/phrase_reader.py",
        "equisymbol/addressed_reader.py",
        s.R / "loss.py",
        s.R / "stability.py",
    )
    check = s.read("check", pin)
    result = s.read("result", check["result"])
    used = s.read("freeze", result["freeze"])
    read = s.read("read", used["read"])
    weights = s.read("weights", read["weights"])
    assert all(x["verified"] for x in (check, result, used, read, weights))
    assert used["files"] == read["files"]
    eyes = {
        k: link.live.Reader.load(Path(weights["indices"][k]), pin=weights["hashes"][k])
        for k in s.ARMS
    }
    group = {k: [] for k in GROUPS}
    with ZipFile(s.file(read, link.INK)) as z:
        bank = link.earlier.Recorder(Published(z))
        for item, (meta, p, q) in zip(
            s.rows(read, link.OLD), link.panel(), strict=True
        ):
            assert all(
                item[k] == v for k, v in orjson.loads(orjson.dumps(meta)).items()
            )
            batch = group[item["corpus"]]
            if len(batch) >= COUNT:
                continue
            row = inspect(item, p, q, eyes, bank)
            batch.append(dict(key=item["id"], **row))
            if len(batch) % 8 == 0:
                print(item["corpus"], len(batch), flush=True)
    assert all(len(x) == COUNT for x in group.values())
    all_rows = sum(group.values(), [])
    files = {"boundaries.gz": c.rows(s.W / "boundaries.gz", all_rows)}
    by_task = {k: statistics(x) for k, x in group.items()}
    together = statistics(all_rows)
    assert (
        c.cost(t)["wall_s"] < 2100 and (s.W / "boundaries.gz").stat().st_size < 1 << 30
    )
    s.finish(
        "radius",
        t,
        b,
        check=pin,
        files=files,
        groups=by_task,
        all=together,
        outputs=together["used"] * len(eyes),
        comparisons=together["used"] * (len(eyes) - 1),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
