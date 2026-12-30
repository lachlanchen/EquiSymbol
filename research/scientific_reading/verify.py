"""Recount rank, overlap and paired intervals from the sealed answer packets."""

from __future__ import annotations

from collections import Counter
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import grade, study as s, papers
from .study import c


def words(raw):
    s = "".join(u for u in raw.lower() if u not in string.punctuation)
    return tuple(re.sub(r"\b(?:the|an|a)\b", " ", s).split())


def convert(d):
    if d["unanswerable"]:
        return "unanswerable"
    if d["yes_no"] is not None:
        return ("no", "yes")[int(d["yes_no"])]
    if d["extractive_spans"]:
        return " ".join(d["extractive_spans"])
    return d["free_form_answer"] or ""


def score(text, gold):
    if not text or not text.strip() or not gold.strip():
        return (0, 0.0)
    a, b = words(text), words(gold)
    if a == b:
        return 1, 1.0
    bag = Counter(a)
    hit = 0
    for t in b:
        if bag[t]:
            hit += 1
            bag[t] -= 1
    return (0, 2 * hit / (len(a) + len(b)))


def recalc(table, acceptable, refs, other, keys, z):
    rank = table["rank"][keys]
    first = rank[0] if rank else None
    x = table["calls"][str(first["location"])] if first else None
    output = None
    if x and not x["error"]:
        ans = Carrier.receive(lexicon(), z.read(x["display"]))
        assert ans.corrections == 0
        if None not in ans.characters:
            output = "".join(ans.characters)
        assert output == x["text"]
    for j in (1, 3, 5):
        assert bool(other["hit" + str(j)]) == any(
            k["field"] in acceptable for k in rank[:j]
        )
    assert other["first"] == (first["field"] if first else None)
    total = [0.0, 0.0]
    joint = [0.0, 0.0]
    for expected, targets in refs:
        for k, v in enumerate(score(output, expected)):
            total[k] = max(total[k], v)
            if first and first["field"] in targets:
                joint[k] = max(joint[k], v)
    assert total == [other["exact"], other["f1"]]
    assert joint == [other["joint_exact"], other["joint_f1"]]
    return output is not None


def archive_check(job, log, raw):
    stage = job["stage"]
    local = iter(log)
    signatures = Counter()
    with ZipFile(s.file(job, stage + "/archive.zip")) as z:
        for i, ((key, r), out) in enumerate(
            zip(raw.items(), s.rows(job, stage + "/index.jsonl.gz"), strict=True)
        ):
            assert out["id"] == c.digest(key)
            signatures["papers"] += 1
            p = papers.fields(r)
            for j, (q, actual) in enumerate(zip(r["qas"], out["queries"], strict=True)):
                t = next(local)
                assert (t["id"], t["serial"], t["index"], t["prompt"]) == (
                    out["id"],
                    i,
                    j,
                    c.digest(q["question_id"]),
                )
                refs = []
                acceptable = set()
                for v in q["answers"]:
                    e = v["answer"]
                    fields = {
                        k
                        for k, u in enumerate(p)
                        if u in e["evidence"]
                        and u
                        and not u.startswith("FLOAT SELECTED")
                    }
                    refs.append((convert(e), fields))
                    acceptable.update(fields)
                assert sorted(acceptable) == t["sites"]
                signatures["questions"] += 1
                for k in s.READERS:
                    m = t["arms"][k]
                    signatures["rankings"] += 1
                    signatures["readable"] += int(
                        recalc(actual, acceptable, refs, m, k, z)
                    )
                    if t["rotation"] is not None:
                        other = out["queries"][t["rotation"]]
                        assert other["query"]["ink"] != actual["query"]["ink"]
                        signatures["rotations"] += 1
                        for n in (1, 3, 5):
                            assert bool(m["exchanged"]["hit" + str(n)]) == any(
                                r["field"] in acceptable for r in other["rank"][k][:n]
                            )
    assert next(local, None) is None
    return signatures


def recount(table, size, expected):
    rng = np.random.default_rng(s.SEED)
    sample = rng.integers(0, size, size=(grade.N, size))
    edges = []
    data = []
    totals = []
    for a, b in grade.comparisons():
        controls = b == "exchanged"
        labels = grade.ROUTING if controls else grade.MEASURES
        idx = len(totals)
        totals.append(np.zeros(size))
        grouped = np.zeros((len(labels), size))
        for r in table:
            u = r["arms"][a]
            if controls and "exchanged" not in u:
                continue
            o = u["exchanged"] if controls else r["arms"][b]
            h = r["serial"]
            grouped[:, h] += [u[m] - o[m] for m in labels]
            totals[idx][h] += 1
        k = a + "-" + b
        assert expected[k]["n"] == totals[idx].sum()
        for j, v in enumerate(labels):
            data.append(grouped[j])
            edges.append((k, v, idx))
    denom = [np.take(v, sample).sum(1) for v in totals]
    largest = 0.0
    for d, (k, m, i) in zip(data, edges, strict=True):
        truth = expected[k][m]
        obs = np.take(d, sample).sum(1) / denom[i]
        bounds = np.percentile(obs, [2.5, 97.5])
        largest = max(
            largest,
            abs(truth["delta"] - d.sum() / totals[i].sum()),
            *abs(bounds - truth["ci"]),
        )
    assert largest < 1.0e-11
    return dict(intervals=len(edges), discrepancy=float(largest))


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "grade.py",
        s.R / "verify.py",
        s.R / "seal.py",
        s.path("result"),
        s.path("seal"),
        "tests/test_paper_scores.py",
    )
    assert __debug__
    d = s.read("result", pin)
    seal, cfg, runs = grade.authorized(d["seal"])
    member, raw = papers.original("dev")
    assert cfg["members"]["dev"] == member
    reviewed = {}
    for v in s.MEDIA:
        rows = list(s.rows(d, v + "-" + grade.LEDGER))
        evidence = archive_check(runs[v], rows, raw)
        exact = recount(rows, len(raw), d["intervals"][v])
        assert grade.aggregate(rows) == d["reports"][v]["all"]
        reviewed[v] = dict(verified=evidence, comparisons=exact)
        print(v, evidence, exact, flush=True)
    selected = grade.decide(d["reports"], d["intervals"], seal)
    assert selected == d["decision"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        seal=d["seal"],
        checks=reviewed,
        decision=selected,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
