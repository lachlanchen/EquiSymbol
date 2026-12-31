"""Expand native probabilities and attribute quotation mass drift, without altering forecasts."""

import math
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import orjson
import torch
from torch.nn import functional as F

from . import stability as old_check
from . import study as s
from .stability import COUNT, GROUPS, INTERVAL, MASK, grammar, link, windows
from .study import c

TRACE = "0986cea4c7620bd035b48ce2e4d322755ec4dddd375752a0270fc1ab6e9d15e6"
NOTE = "6e7bb81982ad1c7b5a1541c90fccc97bb00e4de3a7abd63d0b5a8610e2e5e8b3"


QUOTIENT = "c843093d08e8a46bca102ca23348d16633b87590e4779c8a7cf43d487d3b31cd"


def observed_score(
    *, total, quote_prior, numeric, is_quote, raw, yes, restored, reported
):
    """Trace the two normalizers, using no decoded values for the denominator.

    The service transfers the whole quotation branch mass and its best
    location. Only the numerical part is expanded when it calls choose().
    """
    served = float(quote_prior + numeric.sum(dtype=np.float64))
    peak = min(raw, float(quote_prior)) if is_quote else raw
    assert abs(served - 1) < 2e-5 and total > 0
    assert abs(raw * yes / total - restored) < 1e-10
    # Compare both scores in identical units, also before the common division.
    unscaled = abs(yes * peak - reported * served)
    error = abs(yes * peak / served - reported)
    assert error < 1.0e-10 and unscaled < 1.0e-10, (error, unscaled)
    return dict(
        original_weight_error=unscaled,
        served_error=error,
        served_total=served,
        clipped=raw != peak,
        old_difference=abs(restored * total - reported),
        normalized_difference=abs(restored - reported),
    )


class Trace:
    """One CPU-only audit process. Intercept a single call without changing the returned tensor."""

    def __enter__(self):
        self.values = []
        original = F.log_softmax

        def record(x, *args, **kwargs):
            y = original(x, *args, **kwargs)
            if y.ndim == 2:
                self.values.append((x, y))
            return y

        self.hook = patch.object(F, "log_softmax", record)
        self.hook.start()
        return self

    def __exit__(self, *exc):
        self.hook.stop()

    def extract(self, out):
        (raw,) = [v for v, y in self.values if y is out]
        return raw


def check_partition(parent, total, raw, native):
    """Bound the unnormalised mass residual by observed FP32 conditional errors.
    This diagnostic never substitutes the second evaluation into decisions.
    """
    assert torch.equal(native, parent.log_quote)
    assert torch.equal(torch.log_softmax(raw, -1), native)
    exact = torch.log_softmax(raw.double(), -1)
    assert torch.max(torch.abs(exact.exp().sum(1) - 1)) < 1.0e-10
    kind = parent.log_kind[0].double().exp()
    w = parent.log_view[0].double().exp()
    seen = float(kind[0] * (w * native.double().exp().sum(1)).sum())
    due = float(kind[0] * (w * (native.double().exp() - exact.exp()).sum(1)).sum())
    rebuilt = total - due
    assert abs(rebuilt - 1) < 4e-5, ("nonquote", rebuilt, total)
    return dict(
        residual=total - 1,
        quote=seen,
        corrected=rebuilt - 1,
        traced=due,
        failed=abs(total - 1) >= 4e-5,
    )


def expand(output, g, view, places, packet, source, record):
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
    record.update(check_partition(parent, total, source, word))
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
    record.update(
        observed_score(
            total=total,
            quote_prior=k[0],
            numeric=numeric,
            is_quote=g.best.kind == grammar.QUOTED,
            raw=float(np.concatenate([quote, pooled])[gold - 1]),
            yes=yes,
            restored=float(labels[gold]),
            reported=g.probability,
        )
    )
    price = np.ones_like(labels)
    price[0] = math.exp(g.cutoff)
    assert win == (0 if labels[gold] < price[0] * labels[0] else gold)
    wit = (int(g.best.kind), int(g.best.slot)) if win else None
    assert bool(packet) == bool(win)
    return old_check.PageLaw(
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
    traces = {}
    for name, eye in eyes.items():
        with Trace() as monitor:
            result = eye.model(*args)
        source = monitor.extract(result.positive.log_quote)
        traces[name] = {}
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
            source,
            traces[name],
        )
    old = readings.pop("incoming")
    value, gap = old_check.radius(old)
    return dict(
        answers=len(old.classes),
        routes=len(old.routes),
        limit=value,
        rounding=traces,
        attained_error=gap,
        weight_error=max(z.drift for z in [old, *readings.values()]),
        comparisons={
            k: old_check.comparison(old, v, args[-1], value)
            for k, v in readings.items()
        },
    )


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "radius",
        c.check(s.path("roundoff"), TRACE),
        c.check(s.A / "roundoff.md", NOTE),
        c.check(s.A / "quotient.md", QUOTIENT),
        s.R / "audit_partition.py",
        "tests/test_partition_trace.py",
        c.check(s.A / "stability.md", old_check.PLAN),
        c.check(s.path("kernel"), old_check.PROOF),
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
    trace = s.read("roundoff", TRACE)
    assert trace["verified"] and trace["check"] == pin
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
        bank = link.earlier.Recorder(old_check.Published(z))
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

    by_task = {k: old_check.statistics(x) for k, x in group.items()}
    together = old_check.statistics(all_rows)
    observations = [
        v for row in all_rows if "rounding" in row for v in row["rounding"].values()
    ]
    offsets = group[trace["trace"]["corpus"]][trace["trace"]["ordinal"]]["rounding"][
        trace["trace"]["model"]
    ]
    assert (
        offsets["failed"]
        and abs(offsets["residual"] + 1 - trace["trace"]["positive_sum"]) < 1e-10
    )
    assert len(observations) == together["used"] * len(eyes)
    summary = dict(
        original_failures=sum(row["failed"] for row in observations),
        max_abs_residual=max(abs(row["residual"]) for row in observations),
        max_after_trace=max(abs(row["corrected"]) for row in observations),
        max_score_error=max(row["original_weight_error"] for row in observations),
        max_served_error=max(row["served_error"] for row in observations),
        max_original_difference=max(row["old_difference"] for row in observations),
        raw_score_failures=sum(row["old_difference"] >= 1e-10 for row in observations),
        max_adjusted_difference=max(
            row["normalized_difference"] for row in observations
        ),
        caps=sum(row["clipped"] for row in observations),
        max_served_normalizer_error=max(
            abs(row["served_total"] - 1) for row in observations
        ),
    )
    files = {"boundaries.gz": c.rows(s.W / "boundaries.gz", all_rows)}
    assert (
        c.cost(t)["wall_s"] < 2100 and (s.W / "boundaries.gz").stat().st_size < 1 << 30
    )
    s.finish(
        "radius",
        t,
        b,
        check=pin,
        trace=TRACE,
        rounding=summary,
        files=files,
        groups=by_task,
        all=together,
        outputs=together["used"] * len(eyes),
        comparisons=together["used"] * (len(eyes) - 1),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
