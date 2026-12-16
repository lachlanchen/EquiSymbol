"""Recount the fixed diagnostic OCR scores and source coverage from original training data.

No model import for prediction and no DocVQA validation questions or answers.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict
from time import perf_counter
from pathlib import Path

import numpy as np

from research.stream_legend import sha, read, write
from research.glyph_law.inputs import bounds
from . import archives as a, projection as p


def difference(left, right):
    """Unit insertions, deletions and replacements. No edit-distance library."""
    if left == right:
        return 0
    row = list(range(len(right) + 1))
    for r, u in enumerate(left, 1):
        now = [r]
        for j, v in enumerate(right, 1):
            now.append(min(now[-1] + 1, row[j] + 1, row[j - 1] + int(u != v)))
        row = now
    return row[-1]


def count(z, u, v):
    z.update(
        words=1,
        characters=len(u),
        outputs=len(v),
        edits=difference(u, v),
        exact=int(u == v),
        folded=int(u.lower() == v.lower()),
    )


def assignment(scan, rectangles):
    """Exact integer aspect ratios, including the threshold and tied references."""
    truth = np.asarray(rectangles, dtype="i8").reshape(-1, 4)
    used = np.zeros(len(truth), bool)
    a, b, c, d = truth.T
    area = (c - a) * (d - b)
    order = sorted(range(len(scan["scores"])), key=lambda k: -scan["scores"][k])
    for i in order:
        lft, top, rt, btm = scan["boxes"][i]
        common = (np.minimum(rt, c) - np.maximum(lft, a)).clip(0) * (
            np.minimum(btm, d) - np.maximum(top, b)
        ).clip(0)
        union = area + (rt - lft) * (btm - top) - common
        choices = np.flatnonzero((2 * common >= union) & ~used)
        j = None
        for candidate in choices:
            if j is None or int(common[candidate]) * int(union[j]) > int(common[j]) * int(
                union[candidate]
            ):
                j = int(candidate)
        if j is not None:
            used[j] = True
        yield i, j


def word(digits):
    if not all(1 <= x <= 94 for x in digits):
        raise ValueError("Unknown symbol")
    return "".join(chr(32 + x) for x in digits)


def supplied(measures, record, words):
    keep = [s for s in words if s and " " not in s and len(s) <= 32]
    for m, z in measures.items():
        for left, right in zip(keep, record[m], strict=True):
            count(z, left, word(right))


def locations(z, ref, raw, words):
    expect = ref["words"]
    claimed = set()
    z.update(pages=1, detected=len(words), targets=len(expect))
    for i, j in assignment(raw, ref["rectangles"]):
        if j is None:
            z.update(outputs=len(words[i]), edits=len(words[i]))
        else:
            claimed.add(j)
            count(z, expect[j], words[i])
    z["located"] += len(claimed)
    lost = sum(len(s) for j, s in enumerate(expect) if j not in claimed)
    z.update(edits=lost, characters=lost)


def verify(pin):
    started = perf_counter()
    bounds(6, False)
    out = a.PUBLIC / "optical-check.json"
    ledger = a.PRIVATE / "optical.jsonl.gz"
    crops = a.PRIVATE / "optical-crops.jsonl.gz"
    path = a.PUBLIC / "alignment.json"
    if out.exists() or not __debug__ or sha(path) != pin:
        raise ValueError("Require the original signed measurement and a new destination")
    receipt = read(path)
    assert (
        receipt["complete"] and sha(ledger) == receipt["optical"] and sha(crops) == receipt["supplied"]
    )
    by_doc = defaultdict(list)
    for r in p.g.w.source():
        by_doc[r["docId"]].append(r["answers"])
    docids = set()
    aut = Counter()
    isolated = {k: Counter() for k in ["initial", "adapted"]}
    coverage = defaultdict(Counter)
    refs = dict(p.transcripts())
    with gzip.open(crops, "rb") as separate, gzip.open(ledger, "rb") as whole:
        for order, line in zip(p.order(), whole, strict=True):
            row = json.loads(line)
            assert order == row["image"] and row["failure"] is None
            orig = refs.pop(order["page"])
            questions = by_doc.pop(order["page"])
            if order["fold"] != "diagnostic":
                continue
            raw = row["output"]
            code = [[] for _ in raw["boxes"]]
            for i, lft, rt, k in raw["runs"]:
                assert 0 <= i < len(code) and 0 <= lft < rt <= 64
                code[i].append(k)
            words = [word(w) for w in code]
            docids.add(order["document"])
            locations(aut, orig, raw, words)
            rec = json.loads(next(separate))
            assert rec["image"] == order
            supplied(isolated, rec, orig["words"])
            ref = " ".join(orig["words"])
            pred = " ".join(v or "\ufffd" for v in words)
            for name, fn in (
                ("exact", lambda s: s),
                ("lower", str.lower),
                ("spaceless", lambda s: "".join(s.lower().split())),
            ):
                u, v = fn(ref), fn(pred)
                for alt in questions:
                    vals = [fn(s) for s in alt if s.strip()]
                    x = any(s in u for s in vals)
                    y = any(s in v for s in vals)
                    coverage[name].update(
                        questions=1,
                        source=int(x),
                        camera=int(y),
                        lost=int(x and not y),
                        new=int(y and not x),
                    )
        assert not separate.read(1)
    assert len(docids) == 256 and not refs and not by_doc
    checks = receipt["results"]
    for label, count_data in [("diagnostics", aut), *isolated.items()]:
        saved = checks["diagnostics"] if label == "diagnostics" else checks["supplied"][label]
        assert count_data == {k: v for k, v in saved.items() if isinstance(v, int)}
    original = checks["availability"]["diagnostic"]
    for rule, key in zip(
        ("exact", "lower", "spaceless"), ("verbatim", "lowercase", "joined"), strict=True
    ):
        v = coverage[rule]
        assert v["camera"] == original[key] and v["questions"] == original["questions"]
        assert v["new"] - v["lost"] == v["camera"] - v["source"]
    result = dict(
        source=pin,
        program=sha(Path(__file__)),
        documents=len(docids),
        locations=aut,
        supplied=isolated,
        strings=coverage,
        seconds=perf_counter() - started,
    )
    write(out, result)
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
