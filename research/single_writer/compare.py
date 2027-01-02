"""Separate camera, surface, stop, choice and probability differences."""

from collections import Counter
from hashlib import sha256
import math

from research.glyph_studio.individual import reopen


def key(doc, *, photographed=False):
    if doc is None:
        return None
    b = doc.eqr
    pair = reopen(b, doc.record["eqr_sha256"], Counter(), source=photographed)
    assert len(pair) == doc.record["count"]
    return sha256(b).hexdigest()


def packet(z, k):
    b = z.read(k + ".eqr")
    reopen(b, k, Counter(), source=True)
    return b


def trace(mode, steps):
    if mode == "answer":
        return [(x["action"], x["probability"]) for x in steps]
    return [(x[0], x[2]) for x in steps]


def measured(out):
    obj = out.report
    k = obj["operation"]
    if k == "translate":
        section = obj["translation"]
        runs = list(section["runs"])
        stops = [p["stop"] for p in section["parts"]]
        for part in section["parts"]:
            if part["end_action"] is not None:
                runs.append(part["end_action"])
        # All registered translation sources fit one part. A split is recorded
        # as a surface and trace discrepancy even when the words agree.
        scores = [(r["proposed"], r["choices"][0]["mass"]) for r in runs]
    else:
        w = obj["writing"]
        stops = [w["stop"]]
        scores = trace(k, w["steps" if k == "answer" else "trace"])
    return dict(
        source=key(out.source, photographed=True),
        question=key(out.question, photographed=True),
        stop=stops,
        reply=key(out.reply),
        quote=key(getattr(out, "citation", None)),
        path=scores,
    )


def batch(mode, row, source, q=None):
    ask = mode == "answer"
    article = mode in ("answer", "translate")
    return dict(
        source=source,
        question=q,
        stop=[row["stop"]],
        reply=row["packet" if article else "output"],
        quote=row["quote"] if ask else None,
        path=trace(mode, row["decisions" if ask else "trace"]),
    )


def compare(a, b):
    same = {k: a[k] == b[k] for k in ("source", "question", "stop", "reply", "quote")}
    base = same["source"] and same["question"]
    equal = same["reply"] and same["quote"] and same["stop"]
    runs = all(x[0] == y[0] for x, y in zip(a["path"], b["path"])) and len(
        a["path"]
    ) == len(b["path"])
    error = None
    if runs:
        changes = [abs(x[1] - y[1]) for x, y in zip(a["path"], b["path"], strict=True)]
        assert all(math.isfinite(e) for e in changes)
        error = max(changes, default=0.0)
    return dict(
        **same,
        observed=base,
        answer=equal,
        same=base and equal,
        changed_given_same=base and not equal,
        runs=runs,
        changed_runs_given_same=base and not runs,
        complete_path=base and runs,
        maximum_mass_error=error if base else None,
    )


def totals(rows):
    counts = Counter()
    maximum = 0.0
    for x in rows:
        counts["scheduled"] += 1
        if x is None:
            counts["missing"] += 1
            continue
        counts["processed"] += 1
        for k, v in x.items():
            if isinstance(v, bool):
                counts[k] += int(v)
        gap = x["maximum_mass_error"]
        if gap is not None:
            maximum = max(maximum, gap)
            counts["probabilities_different"] += int(bool(gap))
    return dict(counts=counts, max_abs=maximum)
