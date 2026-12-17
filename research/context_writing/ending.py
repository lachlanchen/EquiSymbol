"""Attribute the observed sentence score gap to four disjoint stop patterns.

This is an accounting identity on saved replies. It estimates no effect
of forcing an end and makes no randomization assumption after stratification.
"""

import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import sys


def read(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed item ledger or score at {path}")
    return data


def summarize(table, left, right):
    total = len(table)
    states = {"both": [], "left": [], "right": [], "neither": []}
    differences = []
    for row in table:
        pair = []
        for a in (left, right):
            y = row["outputs"][a]
            ok = bool(y["answer"]["valid"] and y["answer"]["stop"] == "eos")
            g = y["grades"]
            if ok != g["ended"] or not 0 <= g["ended_chrf"] <= ok:
                raise ValueError("Conflicting or invalid end status")
            pair.append((int(ok), g["ended_chrf"]))
        state = ("neither", "right", "left", "both")[2 * pair[0][0] + pair[1][0]]
        states[state].append((pair[0][1], pair[1][1]))
        differences.append(pair[0][1] - pair[1][1])
    out = {}
    for state, rows in states.items():
        n = len(rows)
        a, b = (fsum(z[j] for z in rows) for j in (0, 1))
        out[state] = dict(
            count=n, left=a / n if n else None, right=b / n if n else None, contribution=(a - b) / total
        )
    gap = fsum(differences) / total
    if not isclose(gap, fsum(d["contribution"] for d in out.values()), abs_tol=1e-12):
        raise ArithmeticError("Gap does not telescope")
    return dict(left=left, right=right, rows=total, gap=gap, patterns=out)


def recount(folded, task, digest):
    root = ("folded" if folded else "context") + "-writing"
    note = ("translation" if folded else "tasks") + "/" + task + ".json"
    path = Path("evidence/stream-v1") / root / note
    info = json.loads(read(path, digest))
    name = ("translation/" + task if folded else task + "/grades") + ".jsonl.gz"
    ink = Path(".local/stream-v1") / root / name
    source = info["ledger" if folded else "file"]
    rows = list(map(json.loads, gzip.decompress(read(ink, source)).splitlines()))
    if len(rows) != info["n"] or info["task"] != task or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Check the full cohort")
    left = "folded" if folded else "context"
    arms = [
        name
        for name in ("shared", "context", "shape", "guided")
        if name != left and name in rows[0]["outputs"]
    ]
    results = {}
    for key in ("all", "en", "zh"):
        table = [r for r in rows if key == "all" or r["direction"] == key]
        results[key] = {right: summarize(table, left, right) for right in arms}
    return dict(summary=digest, ledger=source, scores=results)


def main(mode, prefix, *digests):
    if mode not in ("context", "folded"):
        raise ValueError("Expected context or folded")
    tasks = ("translations", "additional", "fresh") + (("wmt19",) if mode == "folded" else ())
    data = {t: recount(mode == "folded", t, h) for t, h in zip(tasks, digests, strict=True)}
    blob = (
        json.dumps(
            dict(program=sha256(Path(__file__).read_bytes()).hexdigest(), cohorts=data),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    with Path(prefix).open("xb") as f:
        f.write(blob)
    print(sha256(blob).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
