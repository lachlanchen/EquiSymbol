"""Question-aligned alias diagnostics on a sealed reply set. No transcript exports."""

from collections import Counter
import sys
from unicodedata import normalize
import numpy as np
import regex

from . import study as s, questions as q, seal
from .study import c

FILES = (
    s.R / "grade.py",
    s.R / "questions.py",
    s.R / "seal.py",
    s.path("seal"),
    s.path("responses"),
    s.path("questions"),
)
LEDGER = "scores.jsonl.gz"
PAIRS = (("symbols", "vision"), ("combined", "photograph"), ("photograph", "vision"))
METRICS = (
    "occurrence",
    "whole",
    "f1",
    "seconds",
    "positions",
    "steps",
    "chars",
    "cap",
    "valid",
)
UNITS = regex.compile(r"(?V1)\p{Script=Han}|[\p{L}--\p{Script=Han}]+|\p{Nd}+")


def tokenize(text):
    return tuple(UNITS.findall(normalize("NFKC", text).casefold()))


def accepted(entries):
    names = set()
    for row in entries or ():
        for name in (row.get("text"), *(row.get("aliases") or ())):
            if isinstance(name, str) and (tokens := tokenize(name)):
                names.add(tokens)
    return names


def match(text, valid, names):
    observation = tokenize(text) if valid else ()
    bag = Counter(observation)
    perfect = observation in names
    contains = any(
        obs == observation[j : j + len(obs)]
        for obs in names
        for j in range(len(observation) - len(obs) + 1)
    )
    f1 = max(
        (
            2 * sum((bag & Counter(obs)).values()) / (len(observation) + len(obs))
            for obs in names
        ),
        default=0.0,
    )
    return dict(occurrence=int(contains), whole=int(perfect), f1=f1)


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
        j = r["ordinal"] * 4
        suggestion = next(
            a["suggestion"] for a in results[j : j + 4] if a["arm"] == "combined"
        )
        relation = (
            "absent"
            if suggestion is None
            else ("identical" if suggestion == r["question"] else "altered")
        )
        for a in results[j : j + 4]:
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


def summary(v):
    n = len(v)
    if not n:
        return dict(n=0)
    return dict(
        n=n,
        occurrence=sum(r["occurrence"] for r in v),
        whole=sum(r["whole"] for r in v),
        f1=sum(r["f1"] for r in v) / n,
        missing_reference=sum(not r["aliases"] for r in v),
        unavailable=sum(r["failed"] for r in v),
        complete=sum(r["valid"] for r in v),
        caps=sum(r["cap"] for r in v),
        routes=dict(Counter(r["route"] for r in v)),
        prompt_positions=sum(r["positions"] for r in v),
        feedback_steps=sum(r["steps"] for r in v),
        output_marks=sum(r["chars"] for r in v),
        seconds=sum(r["seconds"] for r in v),
        median_s=float(np.median([r["seconds"] for r in v])),
        first_s=v[0]["seconds"],
    )


def draws(n):
    sample = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, (10000, n))
    out = np.zeros_like(sample, dtype=np.float64)
    np.add.at(out, (np.arange(len(out))[:, None], sample), 1.0)
    return out


def line(point, rep):
    low, high = np.quantile(rep, [0.025, 0.975], method="linear")
    return dict(point=float(point), low=float(low), high=float(high))


def contrast(a, b, weights):
    n = weights.shape[1]
    assert [(x["group"], x["ordinal"]) for x in a] == [
        (x["group"], x["ordinal"]) for x in b
    ]

    def values(arm):
        return (
            np.array([[x[k] for k in METRICS] for x in arm], dtype=float)
            .reshape(n, -1, len(METRICS))
            .mean(1)
        )

    after, before = values(a), values(b)
    delta = after - before
    points = delta.mean(0)
    sample = (weights @ delta) / n
    out = {k: line(points[j], sample[:, j]) for j, k in enumerate(METRICS)}
    j = METRICS.index("seconds")
    old, new = before[:, j], after[:, j]
    assert min(old) > 0 and min(new) > 0
    out["time_ratio"] = line(old.sum() / new.sum(), (weights @ old) / (weights @ new))
    for k in ("whole", "occurrence"):
        out[k].update(
            gains=sum(x[k] > y[k] for x, y in zip(a, b, strict=True)),
            losses=sum(x[k] < y[k] for x, y in zip(a, b, strict=True)),
        )
    return out


def analyse(scores, n):
    assert len(scores) == n * 3 * 4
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
            for arm in ("photograph", "combined")
        }
        for k in ("absent", "identical", "altered")
    }
    equiv = sum(r["word_equivalent"] for r in panels["combined"])
    gates = {}
    for arm, old in PAIRS[:2]:
        diff = pairs["all"][arm + "_minus_" + old]
        tests = dict(
            whole=diff["whole"]["low"] > -0.04,
            caps=all(
                stats[k][arm]["caps"] - stats[k][old]["caps"] <= 5 for k in s.LANGS
            ),
        )
        if arm == "symbols":
            tests.update(
                coverage=stats["all"]["symbols"]["routes"].get("symbols", 0)
                >= 0.95 * n * 3,
                occurrence=diff["occurrence"]["low"] > -0.04,
                speed=diff["time_ratio"]["low"] > 1,
            )
        else:
            tests["occurrence"] = diff["occurrence"]["low"] > 0
        gates[arm] = dict(
            eligible=all(tests.values()),
            tests=tests,
            benefit=diff["occurrence"]["low"] > 0,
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
