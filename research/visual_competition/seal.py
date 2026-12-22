"""Rebuild the draw law by tie classes, and test all least favourable completions.

This audit uses the two measured banks, not the producer's mode or stop code.
All counters are computed before reference access.
"""

from collections import Counter
from math import exp, isfinite
import sys
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import reading
from . import study as s, reference as ref
from .study import c


def weights(logits):
    # The binary64 quantum 2^-1074 works for all positive finite exponentials.
    t = max(logits)
    units = []
    for x in logits:
        n, d = exp(float(x) - float(t)).as_integer_ratio()
        assert n > 0
        units.append((1 << 1074) // d * n)
    k = min((x & -x).bit_length() - 1 for x in units)
    return [x >> k for x in units]


def shares(w, scores):
    """Difference of fourth powers attributed in proportion within a tie."""
    assert len(scores) == len(w)
    table = {}
    for i, x in enumerate(scores):
        table.setdefault(x, []).append(i)
    out = [0] * len(w)
    total = 0
    for k in sorted(table):
        group = table[k]
        width = sum(w[j] for j in group)
        p, r = divmod((total + width) ** 4 - total**4, width)
        assert not r
        for j in group:
            out[j] = p * w[j]
        total += width
    assert sum(out) == total**4
    return out


def top(values):
    m = max(values)
    return values.index(m), values.count(m) == 1


def complete(w, seen):
    """An explicit bad completion for each possible rival, if one exists.

    Top-rank the heaviest outsider. Place all outsiders between the candidate
    and its higher rivals; in a third trial put them all at the bottom.
    Comparing entire laws also checks ties among the other items.
    """
    if len(w) == 1:
        return 0
    ids = range(len(w))
    outside = [i for i in ids if i not in seen]
    if not outside:
        j, sole = top(shares(w, [seen[i] for i in ids]))
        return j if sole else None
    if not seen:
        a, b = sorted(ids, key=lambda i: -w[i])[:2]
        # If even the largest site cannot win when forced last, no one
        # else can be a guaranteed strict winner either.
        scores = [-1 if j == a else (1 if j == b else 0) for j in ids]
        return a if top(shares(w, scores)) == (a, True) else None
    assert max(w[j] for j in seen) == max(w)
    ranks = {x: k for k, x in enumerate(sorted(set(seen.values())))}
    known = {j: 2 * ranks[x] for j, x in seen.items()}
    candidate, unique = top(shares(w, [known.get(j, 2 * len(w)) for j in ids]))
    if not unique or candidate not in known:
        return None
    high = max(outside, key=w.__getitem__)
    scenarios = (
        [known.get(j, -1) for j in ids],
        [known.get(j, known[candidate] + 1) for j in ids],
        [known.get(j, 2 * len(w) + int(j == high)) for j in ids],
    )
    for case in scenarios:
        if top(shares(w, case)) != (candidate, True):
            return None
    return candidate


def distance(source, target):
    prev = list(range(len(target) + 1))
    for i, ch in enumerate(source):
        step = [i + 1]
        for j, other in enumerate(target):
            step.append(min(step[-1] + 1, prev[j + 1] + 1, prev[j] + int(ch != other)))
        prev = step
    return prev[-1]


def reader_log(trials, w):
    n = len(w)
    ids = range(n)
    decreasing = sorted(ids, key=lambda i: (-w[i], i))
    y = {}
    for key, record in trials.items():
        take = record["order"]
        assert take == (list(ids) if key == "full" else decreasing[: len(take)])
        assert record["total"] == n and len(take) % 8 == 0
        assert isinstance(record["strict"], bool)
        assert all(isfinite(x) and x <= 1.0e-10 for x in record["scores"])
        y[key] = dict(zip(take, record["scores"], strict=True))
        if key == "early":
            for num in range(0, len(take), 8):
                assert complete(w, {j: y[key][j] for j in take[:num]}) is None
            if len(take) < n:
                assert record["strict"] and record["index"] == complete(w, y[key])
                continue
        assert n == len(take)
        assert top(shares(w, [y[key][j] for j in ids])) == (
            record["index"],
            record["strict"],
        )
    assert set(y) == {"full", "grouped", "early"}
    return y


def decisions(base, cue, trials, text, record):
    name = c.normalize(text["intact"])
    b, g = (weights(base[k]) for k in ("map", "combined"))
    n = len(g)
    assert (
        n
        == len(record["readings"])
        == len(record["foreign"])
        == len(record["auxiliary"])
        == 96
    )
    y = reader_log(trials, g)
    vectors = dict(
        optical=cue["intact"].tolist(),
        auxiliary=record["auxiliary"],
        edit=[],
        spelling=[y["full"][j] for j in range(n)],
    )
    for obs in record["readings"]:
        assert isinstance(obs["end"], bool) and set(obs["text"]) <= set(ref.CHARS)
        assert len(obs["text"]) <= ref.MAX_LEN + 1
        v = c.normalize(obs["text"])
        vectors["edit"].append(
            1.0 - distance(v, name) / max(len(v), len(name)) if name else 0.0
        )
    assert all(
        isfinite(x) and x <= 1e-10 for x in [*vectors["auxiliary"], *record["foreign"]]
    )
    if not name:
        assert not any(record["auxiliary"])
    if not record["cases"]:
        assert not any(vectors["spelling"])
    if not record["exchanged_cases"]:
        assert not any(record["foreign"])
    ans = {k: int(np.argmax(base[k])) for k in ("map", "combined")}
    for k, x in vectors.items():
        ans[k] = top(shares(b, x))[0]
        ans["direct_" + k] = sorted(range(n), key=lambda i: (-x[i], -b[i], i))[0]
        if k in ("auxiliary", "spelling"):
            ans["log_" + k] = top(
                [float(a) + z for a, z in zip(base["map"], x, strict=True)]
            )[0]
    ans["optical_exchanged"] = top(shares(b, cue["exchanged"]))[0]
    ans["recheck_exchanged"] = top(shares(g, record["foreign"]))[0]
    for tag, k in (("recheck", "full"), ("grouped", "grouped"), ("early", "early")):
        ans[tag] = trials[k]["index"]
    assert ans == record["choices"] and set(ans) == set(s.CHOICES)
    return y


def verify(source, record, z, seen, counters, errors):
    old, photo, text, _obs, cue, base = source
    assert all(old[k] == record[k] for k in ("id", "ordinal", "size", "rgb"))
    assert record["packets"] == {k: v["packet"] for k, v in old["queries"].items()}
    assert record["cases"] == len(ref.cases(text["intact"]))
    assert record["empty"] == (not c.normalize(text["intact"]))
    assert record["exchanged_cases"] == len(ref.cases(text["exchanged"]))
    assert 0 <= record["drift"] <= 5e-5
    assert set(record["ns"]) == {
        "grouped",
        "early",
        "full",
        "auxiliary",
        "read",
        "foreign",
    }
    assert all(isinstance(n, int) and n > 0 for n in record["ns"].values())
    trials = record["trials"]
    y = decisions(base, cue, trials, text, record)
    for u, v in (("early", "grouped"), ("grouped", "full"), ("early", "full")):
        label = u + "_vs_" + v
        delta = max((abs(x - y[v][i]) for i, x in y[u].items()), default=0.0)
        counters[label + "_scores"] += int(delta > 0)
        counters[label + "_winner"] += int(trials[u]["index"] != trials[v]["index"])
        errors[label] = max(errors[label], delta)
    errors["matcher"] = max(errors["matcher"], record["drift"])
    outputs = record["outputs"]
    assert set(outputs) == {str(j) for j in record["choices"].values()}
    for i, item in outputs.items():
        assert item["box"] == old["boxes"][int(i)]
        h = item["packet"]
        raw = z.read(h + ".eqg")
        assert h == c.digest(raw)
        mark = reading.opaque(raw)
        assert len(mark.cells) == 1 and mark.cells[0].digest == item["glyph"]
        pixels = photo.crop(tuple(item["box"])).convert("RGBA")
        assert np.array_equal(mark.cells[0].pixels(), np.asarray(pixels))
        seen.add(h)
    counters.update(
        questions=1,
        sites=len(y["full"]),
        answers=len(record["choices"]),
        prefixes=1 + len(y["early"]) // 8,
        outputs=len(outputs),
    )


def closure(pin):
    entry, b = s.read("score", pin)
    assert set(entry["files"]) == {s.RECORDS, s.PIXELS} and entry["original"] == s.EMIT
    assert entry["external"]["weights"] == ref.SHA
    for f, h in entry["files"].items():
        c.check(s.W / f, h)
    return entry, b


def main(pin):
    tick = s.begin("seal")
    entry, b = closure(pin)
    bundle, extra = s.source()
    assert extra.items() <= b.items()
    errors, counters, seen = Counter(), Counter(), set()
    with ZipFile(s.W / s.PIXELS) as z:
        for source, r in zip(s.sequence(bundle), s.records(entry), strict=True):
            verify(source, r, z, seen, counters, errors)
            if counters["questions"] % 300 == 0:
                print(counters["questions"], flush=True)
        assert sorted(z.namelist()) == sorted(k + ".eqg" for k in seen)
    counters["packets"] = len(seen)
    assert all(counters[k] == v for k, v in entry["counts"].items())
    assert counters["questions"] == 1584
    s.release(
        "seal",
        tick,
        b | s.bind(s.R / "seal.py"),
        score=pin,
        verified=True,
        counts=dict(counters),
        maximum=dict(errors),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
