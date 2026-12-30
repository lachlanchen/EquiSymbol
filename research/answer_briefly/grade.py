"""Question-aligned alias diagnostics on a sealed reply set. No transcript exports."""

from collections import Counter
import sys
from research.open_questions.grade import accepted, tokenize, match, summary, contrast
from research.open_questions import study as old
import numpy as np


from . import study as s, questions as q, seal
from .study import c

FILES = (
    s.R / "grade.py",
    old.R / "grade.py",
    s.R / "questions.py",
    s.R / "seal.py",
    s.path("seal"),
    s.path("responses"),
    s.path("questions"),
)
LEDGER = "scores.jsonl.gz"
PAIRS = (
    ("short", "vision"),
    ("print", "photograph"),
    ("symbols", "short"),
    ("combined", "print"),
    ("print", "short"),
)


def score(requests, results, corpus):
    keys = {r["id"] for r in requests}
    bank = {}
    for r in corpus:
        if r["example_id"] in keys:
            previous = bank.setdefault(r["example_id"], r)
            assert previous == r
    assert set(bank) == keys
    expected = [(r["ordinal"], arm) for r in requests for arm in r["arm_order"]]
    assert expected == [(a["ordinal"], a["arm"]) for a in results]
    for r in requests:
        doc = bank[r["id"]]
        assert r["question"] == doc["queries"][r["lang"]]
        assert doc["answers"]["en"][0]["type"] == r["category"]
        names = accepted(doc["answers"].get(r["lang"]))
        j = r["ordinal"] * len(s.ARMS)
        suggestion = next(
            a["suggestion"]
            for a in results[j : j + len(s.ARMS)]
            if a["arm"] == "combined"
        )
        relation = (
            "absent"
            if suggestion is None
            else ("identical" if suggestion == r["question"] else "altered")
        )
        for a in results[j : j + len(s.ARMS)]:
            assert a["group"] == r["group"] and a["lang"] == r["lang"]
            assert a["valid"] == (
                a["text"] is not None and a["stop"] in ("stop", "close")
            )
            keep = {
                k: a[k]
                for k in (
                    "group",
                    "ordinal",
                    "lang",
                    "arm",
                    "route",
                    "valid",
                    "failed",
                    "steps",
                    "chars",
                    "seconds",
                    "positions",
                    "stop",
                )
            }
            yield dict(
                **keep,
                **match(a["text"], a["valid"], names),
                cap=int(a["stop"] == "cap"),
                aliases=len(names),
                category=r["category"],
                proposal=relation,
                word_equivalent=suggestion is not None
                and tokenize(suggestion) == tokenize(r["question"]),
            )


def draws(n):
    sample = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, (10000, n))
    out = np.zeros_like(sample, dtype=np.float64)
    np.add.at(out, (np.arange(len(out))[:, None], sample), 1.0)
    return out


def analyse(scores, n):
    assert len(scores) == n * 3 * len(s.ARMS)
    weights = draws(n)
    stats = {}
    pairs = {}
    for lang in (*s.LANGS, "all"):
        pool = [a for a in scores if lang in ("all", a["lang"])]
        panels = {arm: [a for a in pool if a["arm"] == arm] for arm in s.ARMS}
        stats[lang] = {k: summary(v) for k, v in panels.items()}
        pairs[lang] = {
            k + "_minus_" + other: contrast(panels[k], panels[other], weights)
            for k, other in PAIRS
        }
    joint = {}
    for arm, v in panels.items():
        joint[arm] = {}
        for key in ("occurrence", "whole"):
            counts = Counter(
                sum(x[key] for x in v[i : i + 3]) for i in range(0, len(v), 3)
            )
            joint[arm][key] = [counts[j] for j in range(4)]
    alignment = {
        k: {
            arm: summary([r for r in panels[arm] if r["proposal"] == k])
            for arm in ("print", "combined")
        }
        for k in ("absent", "identical", "altered")
    }
    equiv = sum(r["word_equivalent"] for r in panels["combined"])
    gates = {}
    for arm, baseline in PAIRS[:4]:
        diff = pairs["all"][arm + "_minus_" + baseline]
        whole = diff["whole"]["low"]
        inclusion = diff["occurrence"]["low"]
        speed = diff["time_ratio"]["low"] > 1
        if arm in ("short", "print"):
            tests = dict(
                whole=whole > 0,
                occurrence=inclusion >= -0.05,
                speed=speed,
                finished=all(stats[k][arm]["complete"] >= 0.95 * n for k in s.LANGS),
            )
        elif arm == "symbols":
            tests = dict(
                base=gates["short"]["eligible"],
                whole=whole > -0.04,
                occurrence=inclusion > -0.04,
                speed=speed,
                projection=stats["all"][arm]["routes"].get(arm, 0) >= 0.95 * 3 * n,
                caps=all(
                    stats[k][arm]["caps"] <= stats[k][baseline]["caps"] + 5
                    for k in s.LANGS
                ),
            )
        else:
            tests = dict(
                base=gates["print"]["eligible"],
                whole=whole > 0,
                occurrence=inclusion > 0,
            )
        gates[arm] = dict(
            tests=tests, eligible=all(tests.values()), mention_gain=inclusion > 0
        )
    return dict(
        descriptive=stats,
        contrasts=pairs,
        joint=joint,
        proposals=alignment,
        word_equivalent=equiv,
        decision=gates,
    )


def main(pin):
    t, b = s.begin("result", *FILES)
    closed = s.read("seal", pin)
    requests, _ = q.read(closed["source"])
    scores = list(score(requests, list(s.rows(closed, seal.ROWS)), q.records()))
    result = analyse(scores, s.SIZE)
    files = {LEDGER: c.rows(s.W / LEDGER, scores)}
    assert list(s.rows(dict(files=files), LEDGER)) == scores
    s.finish("result", t, b, seal=pin, files=files, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
