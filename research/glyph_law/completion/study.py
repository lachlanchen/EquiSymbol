"""Append-only chrF2 ceilings on closed ledgers, with no inference or weight changes."""

from __future__ import annotations
from collections import Counter
from math import fsum
import sys
from time import perf_counter

import numpy as np

from research import recount_ilm_external as check
from research.glyph_law import translations as base
from research.glyph_law.completion import bound, independent
from research.glyph_law.length import recount
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

PUBLIC = base.src.PUBLIC / "completion"
PLAN = "7c33e7bfb16f3c670806520558715a150a66df5eedbb1550a09b0c9b2eec0a31"
SIZES = dict(base=512, future=512, student=512, additional=112, agreement=512, long=512)
SEED = 8126006
TRIALS = 10000
ORIGINAL = "1b435b493a4219dd6c18bbe149ec660e5f5835e7491d3b786f735ff6cf879b54"
GROUPS = tuple(c + "_" + d for c in ("opus", "flores") for d in ("en", "zh"))


def paths(study):
    task = base.TASK
    if study == "base":
        return base.RESULT, base.LEDGER, base, base.emit.check, base.emit.VISUAL
    if study == "long":
        from research.glyph_law.length import emit, score

        return score.OUTPUT, score.LEDGER, score, None, emit.ARMS
    if study == "future":
        from research.glyph_law.future import translations as future

        return future.RESULT, future.LEDGER, future, future.emit.check, future.VISUAL
    if study in ("student", "additional"):
        from research.glyph_law.student import translations as small

        task = small.SUPPLEMENT if study == "additional" else task
        return (*small.location(task), small, small.emit.check, small.emit.names(task))
    if study == "agreement":
        from research.glyph_law.agreement import emit as ag

        return (
            ag.STUDY.root / task / "result.json",
            ag.m.HOME / task / "grades.jsonl.gz",
            ag.translate,
            ag.STUDY.check,
            ag.m.ARMS,
        )
    raise ValueError(study)


def grade_audit(rows, labels, n):
    """Check all original grades, including controls, and the cyclic next-pair donor."""
    assert len(rows) == len(labels) == 4 * n
    groups = {}
    counts = Counter()
    for row, label in zip(rows, labels, strict=True):
        assert all(row[k] == label[k] for k in ("id", "corpus", "direction", "key"))
        groups.setdefault(row["corpus"] + "_" + row["direction"], []).append((row, label))
    assert set(groups) == set(GROUPS)
    for name, pairs in groups.items():
        assert len(pairs) == n
        keys = [r["key"] for r, _ in pairs]
        assert len(set(keys)) == n and keys == [r["key"] for r, _ in groups[name[:-2] + "en"]]
        for i, (r, target) in enumerate(pairs):
            other = pairs[(i + 1) % n][1]
            assert r["donor"] == other["id"] and other["answer"] != target["answer"]
            for key, v in r["outputs"].items():
                assert v["answer"]["id"] == r["id"]
                check.compare(
                    v["grades"], check.check_truth(v["answer"], target["answer"], other["answer"])
                )
                counts[key] += 1
    assert set(counts.values()) == {4 * n}
    return counts


def archive(study, pin):
    path, ledger, module, reader, requested = paths(study)
    if not pin or sha(path) != pin or (study == "base" and pin != ORIGINAL):
        raise ValueError("Original numerical release required")
    doc = read(path)
    assert doc["code"] == sha(module.__file__) and doc["trials"] == TRIALS
    task = study if study == "additional" else base.TASK
    if study == "long":
        queries, _, _ = module.e.check(doc["source"])
    else:
        table, _ = reader(task, doc["source"])
        queries = table[task]
    labels = module.labels_for(task, queries) if study == "additional" else base.targets(queries)
    n = SIZES[study]
    rows = list(load_rows(ledger, doc["file"]))
    counts = grade_audit(rows, labels, n)
    verified = recount.intervals(rows, doc["estimates"], doc["seed"], n=n)
    print("original", study, sum(counts.values()), verified, flush=True)
    bind = dict(
        source=doc["source"],
        scores=pin,
        ledger=doc["file"],
        score_code=doc["code"],
        recount=verified,
        original_grades=dict(counts),
        original_seed=doc["seed"],
    )
    if study not in ("additional", "base"):
        assert sha(base.RESULT) == ORIGINAL
        prior = read(base.RESULT)
        short = list(load_rows(base.LEDGER, prior["file"]))
        assert len(short) == len(rows)
        for a, b in zip(short, rows, strict=True):
            assert a["id"] == b["id"]
            if study == "long":
                for arm in requested:
                    assert a["outputs"][arm] == b["outputs"][arm + "_before"]
                b["outputs"]["assistant"] = a["outputs"]["assistant"]
            else:
                assert all(b["outputs"][k] == v for k, v in a["outputs"].items())
        if study == "long":
            assert set(grade_audit(short, labels, n)) == set(short[0]["outputs"])
        bind.update(original=ORIGINAL, original_file=prior["file"])
    return rows, labels, tuple(requested), bind


def item(entry, reference):
    answer = entry["answer"]
    stop = answer["stop"]
    actual = entry["grades"]["ended_chrf"]
    ended = bool(entry["grades"]["ended"])
    assert 0 <= actual <= 1 and ended == (stop == "eos" and answer["valid"])
    can = bool(stop == "cap" and answer["valid"])
    if can:
        c = bound.ceiling(answer["text"], reference)
        independent.verify(answer["text"], reference, c)
        assert abs(c.immediate - entry["grades"]["chrf"]) < 1e-12
        return dict(
            ended=0,
            eligible=1,
            strict=0.0,
            instant=c.immediate,
            upper=c.upper,
            loose=c.loose,
            crossing=int(c.crossing),
            tighter=int(c.upper < c.loose - 1e-12),
            more=int(c.upper > c.immediate + 1e-12),
            perfect=int(c.upper >= 1 - 1e-12),
        )
    assert ended or actual == 0.0
    return dict(
        ended=int(ended),
        eligible=0,
        strict=actual,
        instant=actual,
        upper=actual,
        loose=actual,
        crossing=0,
        tighter=0,
        more=0,
        perfect=0,
    )


def extended(old, new, reference):
    """Compare actual normalized prefixes and the original upper bound."""
    x, y = old["answer"], new["answer"]
    p = bound.normalize(x["text"])
    q = bound.normalize(y["text"])
    u = item(old, reference)
    stayed = p == q
    prefix = q.startswith(p)
    if x["stop"] != "cap":
        assert x == y and stayed
    require = prefix and (bool(u["eligible"]) or x == y or not new["grades"]["ended"])
    if require:
        assert new["grades"]["ended_chrf"] <= u["upper"] + 1e-12
        if u["eligible"]:
            assert new["grades"]["chrf"] <= u["upper"] + 1e-12
    return dict(
        before=u["strict"],
        upper=u["upper"],
        after=new["grades"]["ended_chrf"],
        originally_eligible=u["eligible"],
        preserved=int(prefix),
        unchanged_reading=int(stayed),
        applicable=int(require),
        longer_completed=int(u["eligible"] and new["grades"]["ended"]),
    )


def split_delta(current, comparison):
    ends = np.array([a["ended"] for a in current], dtype=bool)
    other = np.array([v["grades"]["ended"] for v in comparison], dtype=bool)
    a = np.asarray([r["strict"] for r in current])
    b = np.asarray([r["grades"]["ended_chrf"] for r in comparison])
    cases = dict(
        both=ends & other, only_new=ends & ~other, only_old=other & ~ends, neither=~ends & ~other
    )
    values = {k: np.where(mask, a - b, 0.0) for k, mask in cases.items()}
    assert np.array_equal(sum(values.values()), a - b)
    return a - b, values, {k: int(mask.sum()) for k, mask in cases.items()}


def comparisons(study, arm):
    # Signed numerator differences use the full group denominator.
    if study == "base":
        names = (*base.ARMS,)
    elif study == "long":
        names = (arm + "_before", "shared", "dense", "assistant")
    elif study == "additional":
        names = ("address", "shared", "solo", "guided")
    elif study == "student":
        names = ("shared", "dense", "assistant", "solo", "guided")
    elif study == "future":
        names = ("shared", "assistant", "detached", "displaced", "ahead")
    elif study == "agreement":
        names = ("shared", "assistant", "isolated", "first", "last")
    return [key for key in dict.fromkeys(names) if key != arm]


def sample(n, draws=TRIALS, seed=SEED):
    rng = np.random.Generator(np.random.PCG64(seed))

    def freq():
        indices = rng.integers(n, size=(draws, n))
        weights = np.zeros((draws, n))
        np.add.at(weights, (np.arange(draws)[:, None], indices), 1 / n)
        assert np.allclose(weights.sum(axis=1), 1)
        return weights

    return {"opus": freq(), "flores": freq()}


def fields(records):
    return {k: np.array([r[k] for r in records], dtype=float) for k in records[0]}


def cells(study, arm, pairs):
    entries = [r["outputs"][arm] for r, _ in pairs]
    observations = [item(e, label["answer"]) for e, (_, label) in zip(entries, pairs, strict=True)]
    values = fields(observations)
    count = {
        k: int(values.pop(k).sum())
        for k in ("ended", "eligible", "crossing", "tighter", "more", "perfect")
    }
    count["total"] = len(observations)
    count["invalid"] = count["total"] - count["ended"] - count["eligible"]
    values["optimistic_gain"] = values["upper"] - values["strict"]
    values["immediate_gain"] = values["instant"] - values["strict"]
    values["length_gain"] = values["upper"] - values["instant"]
    values["sharpening"] = values["loose"] - values["upper"]
    summary = {}
    for c in comparisons(study, arm):
        controls = [r["outputs"][c] for r, _ in pairs]
        v, z, d = split_delta(observations, controls)
        summary[c] = d
        values[c + "/strict"] = v
        values.update({c + "/" + k: col for k, col in z.items()})
        if c == "assistant":
            values["assistant/upper"] = v + values["optimistic_gain"]
            values["assistant/instant"] = v + values["immediate_gain"]
    if study == "long":
        old = [r["outputs"][arm + "_before"] for r, _ in pairs]
        details = fields(
            [
                extended(o, e, label["answer"])
                for o, e, (_, label) in zip(old, entries, pairs, strict=True)
            ]
        )
        for k, v in details.items():
            if k in ("before", "upper", "after"):
                values["length/" + k] = v
            else:
                count["length/" + k] = int(v.sum())
    return values, count, summary


def interval_table(values, bootstrap, counts, splits):
    out = {}
    for k, v in values.items():
        lo, hi = map(float, np.quantile(bootstrap[k], [0.025, 0.975]))
        out[k] = dict(mean=fsum(v) / len(v), lo=lo, hi=hi)
    for name, d in splits.items():
        assert sum(d.values()) == counts["total"]
        delta = out[name + "/strict"]["mean"]
        pieces = fsum(out[name + "/" + s]["mean"] for s in d)
        assert abs(pieces - delta) < 1e-13
    record = dict(counts=counts, paired=splits, estimates=out)
    if "assistant/upper" in out:
        record.update(ceiling_below_margin=out["assistant/upper"]["hi"] < -0.02)
    if "length/applicable" in counts:
        ok = counts["length/applicable"] == counts["total"]
        record.update(all_applicable=ok)
        if ok:
            assert out["length/after"]["mean"] <= out["length/upper"]["mean"] + 1e-12
    return record


def estimate(rows, labels, study, arms, n, *, draws=TRIALS):
    freq = sample(n, draws)
    grouped = {name: [] for name in GROUPS}
    for row, label in zip(rows, labels, strict=True):
        grouped[row["corpus"] + "_" + row["direction"]].append((row, label))
    assert all(len(g) == n for g in grouped.values())
    for c in freq:
        x, y = (grouped[c + "_" + lang] for lang in ("en", "zh"))
        assert [r["key"] for r, _ in x] == [r["key"] for r, _ in y]
    reports = {}
    for arm in arms:
        group = {}
        counts = Counter()
        total = {}
        terms = []
        replicated = []
        for label, sub in grouped.items():
            matrix, events, pairs = cells(study, arm, sub)
            if terms:
                assert list(matrix) == list(terms[0])
            z = freq[label.split("_")[0]] @ np.column_stack(list(matrix.values()))
            draws_by_name = dict(zip(matrix, z.T, strict=True))
            group[label] = interval_table(matrix, draws_by_name, events, pairs)
            terms.append(matrix)
            replicated.append(draws_by_name)
            counts.update(events)
            for key, tallies in pairs.items():
                total.setdefault(key, Counter()).update(tallies)
        combined = {k: np.concatenate([g[k] for g in terms]) for k in terms[0]}
        bootstrap = {k: sum(g[k] for g in replicated) / 4 for k in combined}
        group["macro"] = interval_table(
            combined, bootstrap, dict(counts), {k: dict(c) for k, c in total.items()}
        )
        reports[arm] = group
        print(
            "complete",
            study,
            arm,
            counts["eligible"],
            *(round(group["macro"]["estimates"][k]["mean"], 6) for k in ("strict", "instant", "upper")),
            flush=True,
        )
    return reports


def main(study, pin):
    start = perf_counter()
    cg = base.src.bounds(8, False)
    if not __debug__ or study not in SIZES or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Expected registered study and assertion checks")
    dest = PUBLIC / (study + ".json")
    if dest.exists():
        raise FileExistsError("Preserve earlier result")
    rows, labels, arms, bindings = archive(study, pin)
    result = estimate(rows, labels, study, arms, SIZES[study])
    cost = base.src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        dest,
        dict(
            study=study,
            protocol=PLAN,
            bindings=bindings,
            code=sha(__file__),
            dependencies={m.__name__: sha(m.__file__) for m in (bound, independent, check, recount)},
            seed=SEED,
            trials=TRIALS,
            sentence_pairs_per_corpus=SIZES[study],
            results=result,
            cost=cost,
        ),
    )
    print("terminal", sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
