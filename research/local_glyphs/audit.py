"""Recount private visible records without the production scoring functions."""

from collections import Counter, defaultdict
from statistics import mean
import math
import sys
import unicodedata
import numpy as np
from equisymbol.local_glyphs.symbols import FIELD, OPAQUE
from . import study as s, course, pictures, verify, grade, census
from .study import c


def peel(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def chrf(x, y):
    x, y = map(peel, (x, y))
    score = []
    for n in range(1, min(len(x), len(y), 6) + 1):

        def features(z):
            return Counter(zip(*(z[j:] for j in range(n)), strict=False))

        a, b = features(x), features(y)
        score.append(
            5
            * sum(min(v, b[key]) for key, v in a.items())
            / (sum(a.values()) + 4 * sum(b.values()))
        )
    return mean(score) if score else 0.0


def carve(text, drawings, slots):
    sequence = []
    pieces = []
    raw = []
    markers = iter(drawings)
    pending = 0

    def unbound(block):
        for ch in block:
            if ch == OPAQUE:
                glyph = tuple(next(markers))
                sequence.append(glyph)
                raw.append(slots.get(glyph, OPAQUE))
            else:
                raw.append(ch)
                pieces.append(ch)

    for item in FIELD.finditer(text):
        if item[0] == "%%":
            continue
        unbound(text[pending : item.start()])
        sequence.append(item[0])
        raw.append(item[0])
        pending = item.end()
    unbound(text[pending:])
    assert next(markers, None) is None
    return sequence, "".join(raw), "".join(pieces)


def recount(row, x, y, digests):
    shift = {"drawn": 0, "turned": 1}.get(row["group"])
    names = carve(x, [], {})[0]
    mapping = {}
    if shift is not None:
        for name in names:
            if name not in mapping:
                mapping[name] = (digests[shift + len(mapping)],) * 2
    expected, _, clean = carve(y, [], {})
    seq = [mapping.get(key, key) for key in expected]
    guess, text, bare = carve(
        row["display"], row["hidden"], {v: k for k, v in mapping.items()}
    )
    stop = row["stop"] == "eos" and bool(text.strip())
    return (
        float(stop),
        float(stop and seq == guess),
        chrf(text, y),
        chrf(bare, clean),
        float(stop and text == y and seq == guess),
    )


def verify_group(rows, ids, actual, families, stats):
    names = ("frozen", "free", "frame")
    evaluation = ("stopped", "fields", "order", "bare", "exact")
    values = np.array([[actual[i, k] for k in names] for i in ids], dtype=np.float64)
    groups = sorted({families[i] for i in ids})
    by_group = defaultdict(list)
    for j, i in enumerate(ids):
        by_group[families[i]].append(j)
    n = len(groups)
    sizes = np.array([len(by_group[g]) for g in groups])
    rng = np.random.default_rng(20270103)
    indices = rng.choice(n, size=(10000, n), replace=True)
    frequency = np.zeros((10000, n), dtype=np.int32)
    np.add.at(frequency, (np.arange(10000)[:, None], indices), 1)
    denom = frequency @ sizes
    deltas = []
    for mode, k in enumerate(names):
        for column, field in enumerate(evaluation):
            observed = values[:, mode, column]
            aggregate = (
                float(observed.mean()) if column in (2, 3) else float(observed.sum())
            )
            deltas.append(abs(aggregate - stats["all"]["methods"][k][field]))
            if mode == 2:
                continue
            diff = values[:, 2, column] - observed
            grouped = np.array([math.fsum(diff[by_group[g]]) for g in groups])
            draws = frequency @ grouped / denom
            table = stats["contrast"][k][field]
            deltas.extend(
                abs(a - b)
                for a, b in zip(
                    [diff.mean(), *np.percentile(draws, [2.5, 97.5])],
                    [table["mean"], *table["ci"]],
                    strict=True,
                )
            )
    assert sizes.sum() == rows and len(ids) == rows
    return max(deltas)


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.R / "grade.py",
        *course.files(),
        c.check(s.path("score"), pin),
        s.path("verification"),
    )
    score = s.read("score", pin)
    answers = s.read("verification", score["verification"])
    original, signs = pictures.setup()
    source = {r["id"]: r["source"] for r in pictures.ask(original)}
    refs = {v["id"]: v["target"] for v in s.rows(original, census.ANSWER)}
    assert list(source) == list(refs)
    families = {v["id"]: v["family"] for v in original["roster"]}
    saved = {(x["id"], x["group"]): x["methods"] for x in s.rows(score, grade.SCORES)}
    actual = defaultdict(dict)
    shapes = [g.digest for g in signs]
    errors = []
    count = 0
    for r in s.rows(answers, verify.DATA):
        name, id_, kind = r["group"], r["id"], r["system"]
        y = recount(r, source[id_], refs[id_], shapes)
        actual[name][id_, kind] = y
        recorded = saved[id_, name][kind]
        assert recorded["packet"] == r["packet"]
        expected = [
            recorded[v] for v in ("stopped", "fields", "order", "bare", "exact")
        ]
        errors.append(max(abs(a - b) for a, b in zip(y, expected, strict=True)))
        count += 1
    assert count == 4992 and len(saved) == 1664
    limits = {}
    for name, cases in actual.items():
        n = 128 if name == "print" else 512
        limits[name] = verify_group(
            n, list(source)[:n], cases, families, score["panels"][name]
        )
    assert max([*limits.values(), *errors]) < 1e-12
    print(max(errors), limits, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        verification=score["verification"],
        count=count,
        intervals=40,
        max_item=max(errors),
        max_aggregate=limits,
        advance=score["advance"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
