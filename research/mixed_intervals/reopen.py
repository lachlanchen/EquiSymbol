"""Reconstruct the full interval laws and source pixels without the answer key."""

from collections import Counter
from dataclasses import asdict
import sys
import numpy as np
from zipfile import ZipFile
from equisymbol.mixed_intervals import reader, sight, edges
from equisymbol.ink_translation.addresses import pixels
from research.mixed_quotes import read, study as prior
from research.marked_paragraphs import capture
from . import study as s, fit, emit, course
from .study import c

CODE = [*emit.CODE, s.R / "reopen.py"]


def independent(raw, bias, choice):
    """Recompute the softmax with independent cumulative sums and float64."""
    x = raw.astype("f8")
    p = np.concatenate(([0.0], np.cumsum(x[:, 2])))
    n = len(x)
    start = np.arange(n)[:, None]
    width = np.arange(1, 1 + min(n, 128))
    a, b = np.nonzero(start + width <= n)
    b = b + a + 1
    v = x[a, 0] + x[b - 1, 1] + (p[b] - p[a]) / np.sqrt(b - a) + bias[b - a - 1]
    top = v.max()
    prob = np.exp(v - top)
    loc = (a == choice.start) & (b == choice.stop)
    assert len(v) == choice.count and loc.sum() == 1
    loss = float(top - v[loc][0])
    drift = abs(float(prob[loc][0] / prob.sum()) - choice.probability)
    return int(np.argmax(v) != np.flatnonzero(loc)[0]), loss, drift


def labels(book, page):
    ink = book.base.ink
    return [
        ink.names[ink.inverse.get(pixels(g), 1)] or "\ufffc" for g in page.reading.cells
    ]


def main(pin):
    t, b = s.begin("reopen", *CODE, c.check(s.path("emit"), pin))
    outputs = s.read("emit", pin)
    camera = prior.read("read", outputs["source"])
    train = s.read("fit", outputs["fit"])
    layers = {k: fit.load(train, k, "cpu") for k in fit.POLICIES}
    book = course.Book(course.previous.marks.extend(course.previous.structure.tapes()))
    ledger = iter(s.rows(outputs, emit.REPLIES))
    rows = list(prior.rows(camera, read.DATA))
    used = set()
    counts = Counter()
    by_arm = {k: Counter() for k in layers}
    maximum = drift = 0.0
    with ZipFile(prior.file(camera, read.PAGES)) as pages, ZipFile(
        s.file(outputs, emit.INK)
    ) as results:
        for i, page in enumerate(rows):
            raw = capture.get(pages, page["page"]) if page.get("page") else None
            names = labels(book, raw) if raw else []
            blind = None
            for j, k in enumerate(page["questions"]):
                q = capture.get(pages, k)
                entry = next(ledger)
                assert (
                    entry["ordinal"],
                    entry["j"],
                    entry["photo"],
                    entry["page"],
                    entry["question"],
                ) == (i, j, page["photo"], page.get("page"), k)
                if j:
                    assert entry["arms"]["before"] == blind
                blind = entry["arms"]["before"]
                for arm, layer in layers.items():
                    x = entry["arms"][arm]
                    by_arm[arm][x["status"]] += 1
                    if raw is None:
                        assert x == {"status": "camera"}
                        continue
                    try:
                        query = sight.Query.open(
                            book, raw.eqr, q.eqr if arm == "read" else None
                        )
                    except sight.Outside as err:
                        assert x == {"status": str(err)}
                        continue
                    assert x["status"] == "answered" and x["stop"] == "interval"
                    assert (x["steps"], x["runs"], x["page_marks"]) == (
                        len(query.ids),
                        len(query.runs),
                        len(raw),
                    )
                    blob = results.read(x["values"] + ".edges")
                    used.update((x["values"] + ".edges", x["packet"] + ".eqr"))
                    assert c.digest(blob) == x["values"] and len(blob) == 12 * len(raw)
                    values = np.frombuffer(blob, dtype="<f4").reshape(-1, 3).copy()
                    bias = layer.bias.detach()
                    decision = reader.choose(values, bias)
                    assert asdict(decision) == x["interval"]
                    swap, diff, err = independent(
                        values, bias.numpy().astype("f8"), decision
                    )
                    counts["double_changes"] += swap
                    maximum = max(diff, maximum)
                    drift = max(err, drift)
                    lo, hi = decision.start, decision.stop
                    result = capture.get(results, x["packet"])
                    assert (
                        result == raw.select(lo, hi)
                        and result.eqr == raw.select(lo, hi).eqr
                    )
                    assert "".join(names[lo:hi]) == x["text"]
                    assert 1 <= len(result) == hi - lo <= edges.WINDOW
                    counts["glyphs"] += len(result)
                    counts["intervals"] += decision.count
                    counts["verified"] += 1
                    counts["unnamed"] += int("\ufffc" in x["text"])
                    counts["different_planes"] += int(result.original != result.reading)
            counts["pages"] += 1
        assert (
            not next(ledger, None)
            and set(results.namelist()) == used
            and len(results.namelist()) == len(used)
        )
    assert all(dict(by_arm[k]) == outputs["outcomes"][k] for k in layers)
    assert counts["pages"] == 676 and maximum < 0.001 and drift < 0.001
    print(counts, maximum, drift, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        camera=outputs["source"],
        counts=counts,
        by_arm=by_arm,
        regret=maximum,
        probability_drift=drift,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
