"""Report equal-language paired differences on sealed four-slot predictions."""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np
from research import audit_stream_rotation as audit
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha
from research.stream_exam_kit import save_rows, load_rows

emit = audit.emit
data = emit.data
ARMS = emit.ARMS
DRAWS = 10000
SEED = 20261227
HERE = "research/grade_stream_rotation.py"
RESULT = data.PUBLIC / "result.json"
LEDGER = data.PRIVATE / "scores.jsonl.gz"


def outcome(a, b, i, j):
    assert 0 <= a < b and 0 <= i < j
    return dict(
        exact=int((a, b) == (i, j)),
        start=int(a == i),
        width=int(b - a == j - i),
        contain=int(a <= i < j <= b),
        touch=int(a < j and i < b),
        truncated=int(i <= a < b <= j and (a, b) != (i, j)),
        length=b - a,
    )


def results(rows):
    info = data.verify(emit.SOURCE)

    def load(key):
        return load_rows(data.STORE / key, info["files"][key])

    for r, m, x in zip(rows, load("answers.gz"), load("inputs.gz"), strict=True):
        assert r["index"] == m["index"] == x["index"]
        i, j = m["start"], m["end"]
        assert m["target"] == x["p"][i:j]
        cols = {}
        for a in ARMS:
            z = r["arms"][a]
            left, right = z["left"], z["right"]
            v = outcome(left, right, i, j)
            assert v["exact"] == int(x["p"][left:right] == m["target"])
            cols[a] = v | dict(picture=z["sha256"])
        yield {k: m[k] for k in ("index", "group", "lang", "mode", "turn", "erased", "slot")} | dict(
            arms=cols
        )


def bstrap(x, y):
    gen = np.random.Generator(np.random.PCG64(SEED))
    trial = np.zeros(DRAWS, dtype="f8")
    diff = 0.0
    count = Counter()
    for lang in data.LANG:
        left, right = [np.asarray(v[lang], dtype="i1") for v in (x, y)]
        if left.shape != right.shape or not len(left) or left.ndim != 1:
            raise ValueError("Missing matched language")
        d = left - right
        trial += d[gen.integers(len(d), size=(DRAWS, len(d)))].mean(1) / 2
        diff += float(d.mean()) / 2
        count.update(wins=int((d > 0).sum()), losses=int((d < 0).sum()), articles=len(d))
    lo, hi = np.percentile(trial, [2.5, 97.5])
    return dict(**count, change=diff, lower=float(lo), upper=float(hi))


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        q = (r["lang"], r["mode"], r["erased"], r["group"])
        z = (r["slot"], r["turn"])
        assert z not in groups[q]
        groups[q][z] = r["arms"]
    stats = defaultdict(lambda: defaultdict(Counter))
    joint = defaultdict(list)
    for (lang, mode, erase, group), values in sorted(groups.items()):
        expected = {(s, t) for s in (0, 1) for t in range(data.MODES[mode])}
        assert values.keys() == expected
        key = lang + "/" + mode + ("/erased" if erase else "/question")
        for a in ARMS:
            hits = [v[a] for v in values.values()]
            whole = int(all(y["exact"] for y in hits))
            stats[key][a].update(
                articles=1,
                complete=whole,
                failed=1 - whole,
                none=int(not any(y["exact"] for y in hits)),
                questions=len(hits),
            )
            for row in hits:
                stats[key][a].update({k: v for k, v in row.items() if k != "picture"})
            joint[mode, erase, a, lang].append((group, whole))

    def compare(mode, left, other, blank=0):
        x, y = {}, {}
        for lang in data.LANG:
            actual = joint[mode, 0, left, lang]
            baseline = joint[mode, blank, other, lang]
            assert [g for g, _ in actual] == [g for g, _ in baseline]
            x[lang] = [v for _, v in actual]
            y[lang] = [v for _, v in baseline]
        return bstrap(x, y)

    contrasts = {}
    for mode in data.MODES:
        contrasts[mode] = {
            a + "-" + b: compare(mode, a, b)
            for a, b in (("mean", "repeat"), ("worst", "repeat"), ("worst", "mean"), ("repeat", "shift"))
        }
        contrasts[mode].update({a + "-blank": compare(mode, a, a, 1) for a in ARMS})
    main = contrasts["four"]
    passes = {
        a: min(main[a + "-repeat"]["lower"], main[a + "-blank"]["lower"]) > 0 for a in ("mean", "worst")
    }
    return dict(
        by_language=stats,
        differences=contrasts,
        transfer=passes,
        maximum_advantage=passes["worst"] and main["worst-mean"]["lower"] > 0,
    )


def main(pin, review):
    t = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise ValueError("Existing score")
    rows = list(results(audit.checked(pin, review)))
    assert len(rows) == 6144
    stats = summarize(rows)
    digest = save_rows(LEDGER, rows)
    assert rows == list(load_rows(LEDGER, digest))
    doc = dict(
        **stats,
        freeze=pin,
        audit=review,
        program=sha(HERE),
        private=digest,
        draws=DRAWS,
        seed=SEED,
        cost=receipt(root, t),
    )
    assert not doc["cost"]["swap_bytes"]
    write(RESULT, doc)
    print(sha(RESULT), doc["transfer"], doc["maximum_advantage"], doc["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
