"""Evaluate the integer score hypotheses in StreamOriginalSpan on both archived endpoint tables."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from time import perf_counter
import sys

import numpy as np

from research import check_stream_image_pointer as audit
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

SCOPE = "research/formal/StreamOriginalSpan.lean"
LEAN = "evidence/stream-v1/theory/original-span.json"
SCRIPT = "research/check_stream_interval_stability.py"
OUT = audit.trial.OUT / "stability.json"
LEDGER = audit.trial.OUT / "stability.jsonl.gz"


def scale(a, b):
    if a.dtype != np.float32 or b.dtype != np.float32 or a.ndim != 1 or b.shape != a.shape:
        raise ValueError("Two equally shaped binary32 vectors are required")
    v = np.stack([a, b])
    if not np.isfinite(v).all():
        raise ValueError("Work over the finite legal addresses")
    # A normal binary32 has at most 24 significant bits. Leave three spare
    # magnitude bits for the four summands in the drift, including their signs.
    _, exps = np.frexp(v)
    nonzero = exps[v != 0]
    if not nonzero.size:
        return np.zeros_like(v, dtype=np.int64), 0
    shift = 24 - int(nonzero.min())
    t = np.ldexp(v.astype(np.float64), shift)
    if int(nonzero.max()) + shift <= 60:
        w = t.astype(np.int64)
    else:
        w = np.frompyfunc(int, 1, 1)(t)
    assert np.array_equal(np.ldexp(w.astype(np.float64), -shift), v)
    return w, shift


def decision(a, b):
    (x, y), s = scale(a, b)
    i = int(x.argmax())
    j = int(y.argmax())
    if len(x) < 2:
        raise ValueError("No competitors")
    valid = np.arange(len(x)) != i
    lead = x[i] - x[valid]
    drift = (y[valid] - x[valid]) - (y[i] - x[i])
    m, d = int(lead.min()), int(drift.max())
    strict = int((lead - drift).min())
    assert m >= 0 and strict == int(y[i] - y[valid].max())
    certified = d < m
    if certified:
        assert strict > 0 and i == j
    if i != j:
        assert int(x[i] - x[j]) <= int(y[j] - x[j] - (y[i] - x[i]))
    return dict(
        scale=s,
        margin=m,
        drift=d,
        remaining=strict,
        strict=strict > 0,
        bounded=certified,
        changed=i != j,
        terms=len(x),
        wide=x.dtype == object,
    )


def address(v, n):
    data = np.frombuffer(v, "<f4").reshape(n, 96)
    legal = np.arange(n)[:, None] + np.arange(96)[None, :] < n
    assert np.all(np.isneginf(data[~legal]))
    flat = int(data.argmax())
    return data[legal], (flat // 96, flat // 96 + flat % 96 + 1)


def report(a, b, yes, no, key):
    first = key[a]
    second = key[b]
    if first is None or second is None:
        assert first is second
        return dict(missing=True)
    assert yes[1] == (first["left"], first["right"]) and no[1] == (second["left"], second["right"])
    changes = decision(yes[0], no[0])
    assert changes["changed"] == (yes[1] != no[1])
    return changes | dict(missing=False, unchanged_ink=first["sha256"] == second["sha256"])


def summarize(rows):
    groups = {}
    for r in rows:
        for arm, stat in r["effects"].items():
            for g in ("all", "/".join([r["task"], r["lang"], r["view"]])):
                counts = groups.setdefault(g, {}).setdefault(arm, Counter())
                counts["n"] += 1
                if stat["missing"]:
                    counts["missing"] += 1
                    continue
                counts["terms"] += stat["terms"]
                for key in ("bounded", "strict", "changed", "unchanged_ink", "wide", "up", "down"):
                    counts[key] += int(stat[key])
                counts["actual_tie"] += int(stat["margin"] == 0)
                counts["suppressed_tie_at_both"] += int(stat["remaining"] == 0)
                counts["correct_bounded"] += int(stat["correct"] and stat["bounded"])
                counts["wrong_bounded"] += int(not stat["correct"] and stat["bounded"])
    return groups


def main(pin, proof):
    t = perf_counter()
    cg = cpu()
    if (
        OUT.exists()
        or LEDGER.exists()
        or not __debug__
        or sha(audit.REPORT) != pin
        or sha(LEAN) != proof
    ):
        raise ValueError("Require verified rows and proof receipts")
    from pathlib import Path

    module = read(Path(LEAN))["modules"][SCOPE]
    assert module["source"] == sha(SCOPE) and module["count"] == 9
    verified = read(audit.REPORT)
    _, answers = audit.trial.verify(verified["freeze"])
    actual = load_rows(audit.grade.LEDGER, verified["grades"])
    rows = []
    with ExitStack() as stack:
        files = {
            a: stack.enter_context((audit.trial.ROOT / (a + ".logits")).open("rb"))
            for arm in ("native", "partner")
            for a in (arm, arm + "-suppressed")
        }
        for r, answer in zip(actual, answers, strict=True):
            row = {k: r[k] for k in ("index", "task", "lang", "view")}
            assert row["index"] == len(rows)
            n = r["length"]
            terms = {
                k: address(audit.checked(f, n * 384, answer["scores"][k]), n) for k, f in files.items()
            }
            row["effects"] = {}
            for arm in ("native", "partner"):
                other = arm + "-suppressed"
                value = report(arm, other, terms[arm], terms[other], answer["arms"])
                x, y = [bool(r["arms"][k]["exact"]) for k in (arm, other)]
                if x != y:
                    assert value["changed"] and not value["unchanged_ink"]
                row["effects"][arm] = value | dict(correct=x, up=x and not y, down=y and not x)
            rows.append(row)
        assert all(not f.read(1) for f in files.values()) and len(rows) == 3078
    groups = summarize(rows)
    ledger = save_rows(LEDGER, rows)
    assert summarize(load_rows(LEDGER, ledger)) == groups
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            verification=pin,
            proof=proof,
            ledger=ledger,
            totals=groups,
            cost=receipt(cg, t),
        ),
    )
    print("checked", sha(OUT), groups["all"])


if __name__ == "__main__":
    main(*sys.argv[1:])
