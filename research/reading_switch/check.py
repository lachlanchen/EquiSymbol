"""Recount the complete paired decisions. No second call to a trained network."""

from collections import Counter
from fractions import Fraction
from itertools import chain
import re
import sys
import unicodedata
from numpy.random import Generator, PCG64
import numpy as np
from rapidfuzz.distance import Levenshtein
from . import grade as main_score, study as s
from .study import c


def interval(matrix, units):
    rng = Generator(PCG64(30270214))
    shifts = np.zeros((10000, 2))
    first = 0
    for n in (384, 256, 256, 160):
        keys = units[first : first + n]
        groups = dict.fromkeys(keys)
        code = {k: i for i, k in enumerate(groups)}
        assert len(code) > 1
        idx = np.array([code[v] for v in keys])
        z = matrix[first : first + n]
        deltas = z[:, 2, None] - z[:, :2]
        p = np.bincount(idx)
        x = np.bincount(idx, weights=deltas[:, 0])
        y = np.bincount(idx, weights=deltas[:, 1])
        take = rng.integers(len(groups), size=(10000, len(groups)))
        den = p[take].sum(1)
        shifts[:, 0] += x[take].sum(1) / den * n / 1056
        shifts[:, 1] += y[take].sum(1) / den * n / 1056
        first += n
    return np.quantile(shifts, [0.025, 0.975], axis=0).T


def clean(string):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", string or "").casefold())


def verify_shift(record, gain):
    w = [Fraction(n, 1056) for n in (384, 256, 256, 160)]
    d = [
        Fraction(int(sum(chunk)), len(chunk))
        for chunk in np.split(gain, [384, 640, 896])
    ]
    assert (
        list(map(Fraction, record["shares"])) == w
        and list(map(Fraction, record["gaps"])) == d
    )
    gap = Fraction(int(sum(gain)), 1056)
    assert Fraction(record["gap"]) == gap
    m = min(d)
    ties = (record["first_tie"],) if record["first_tie"] else ()
    assert bool(ties) == (gap > 0 >= m)
    for q in chain(record["shifts"], ties):
        v = list(map(Fraction, q["after"]))
        e, a = Fraction(q["budget"]), Fraction(q["slope"])
        tv = sum(abs(x - y) for x, y in zip(w, v, strict=True)) / 2
        assert min(v) >= 0 and sum(v) == 1 and tv == Fraction(q["tv"]) <= e and a >= 0
        direct = sum(x * y for x, y in zip(v, d, strict=True))
        dual = sum(x * min(y, m + a) for x, y in zip(w, d, strict=True)) - e * a
        assert direct == dual == Fraction(q["gap"])
        if q in ties:
            assert not direct and a > 0 and e == tv


def verify(doc):
    _, _, docs, raw, blocks = main_score.released(doc["seal"])
    order = tuple(s.ARMS)
    refs = main_score.references(docs)
    ledger = list(c.consume(s.WORK / s.GRADES, doc["rows"]))
    assert len(ledger) == len(docs) == len(refs) == 1056
    matrix = np.zeros((1056, 3), dtype=int)
    for i, ((alternatives, cluster), entry) in enumerate(
        zip(refs, ledger, strict=True)
    ):
        assert (
            entry["index"] == i
            and entry["gold"] == s.sign(alternatives)
            and entry["topic"] == cluster
            and entry["unit"] == docs[i]["unit"]
        )
        gold = {clean(w) for w in alternatives} - {""}
        for j, k in enumerate(order):
            r = raw[i, k]["reply"]
            word = clean(r["text"])
            done = r["stop"] in {"complete", "eos"} and bool(word)
            exact = done and word in gold
            em = (
                0
                if not done
                else max(
                    [0.0]
                    + [
                        1 - Levenshtein.distance(word, y) / max(len(word), len(y))
                        for y in gold
                    ]
                )
            )
            arm = entry["arms"][k]
            assert (
                exact == arm["exact"]
                and int(done) == arm["available"]
                and abs(em - arm["similarity"]) < 1e-12
            )
            matrix[i, j] = exact
    for name in s.GROUPS:
        where = [j for j, r in enumerate(docs) if r["family"] == name]
        for j, k in enumerate(order):
            assert matrix[where, j].sum() == doc["workloads"][name][k]["exact"]
    for j, k in enumerate(order):
        r = doc["all"][k]
        assert matrix[:, j].sum() == r["exact"] and r["ns"] == sum(
            raw[i, k]["ns"] for i in range(1056)
        )
        assert (
            sum(v["elapsed"] for v in blocks if v["method"] == k)
            == doc["execution"][k]["block_ns"]
        )
        observed = doc["execution"][k]["board_joules"]
        if observed is not None:
            total = sum(
                right["boards"][0]["millijoules"] - left["boards"][0]["millijoules"]
                for left, right in (x["boundary"] for x in blocks if x["method"] == k)
            )
            assert abs(total / 1000 - observed) < 1e-6
        if j < 2:
            changes = matrix[:, 2] - matrix[:, j]
            assert (
                Counter(map(int, changes))[1] == r["gains"]
                and Counter(map(int, changes))[-1] == r["losses"]
            )
            verify_shift(doc["sensitivity"][k], changes)
    delta = 0.0
    for label, field in [("primary", "unit"), ("topics", "topic")]:
        test = interval(matrix, [x[field] for x in ledger])
        delta = max(
            delta,
            float(np.abs(test - np.array([doc[label][m] for m in s.ARMS[:2]])).max()),
        )
    assert delta < 1e-12
    return dict(
        calls=int(matrix.size),
        agreements={a: int(matrix[:, j].sum()) for j, a in enumerate(order)},
        delta=delta,
        units=len(set(d["unit"] for d in ledger)),
        levels=len(doc["sensitivity"]),
        verified=True,
    )


def main(pin):
    t, b = s.begin("check", s.ROOT / "check.py", c.check(s.file("result"), pin))
    score = s.read("result", pin)
    facts = verify(score)
    s.end("check", t, b, result=pin, **facts)


if __name__ == "__main__":
    main(*sys.argv[1:])
