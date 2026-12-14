"""Compare native free replies, not a choice among the reference answers."""

from collections import defaultdict, Counter
import sys
from time import perf_counter
import numpy as np
from rapidfuzz.distance import Levenshtein

from research import emit_stream_entrance as run
from research import verify_stream_entrance as check
from research import grade_stream_reading_transfer as old
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows

HERE = "research/grade_stream_entrance.py"
OUT = run.PUBLIC / "result.json"
ANSWERS = run.LOCAL / "grades.jsonl.gz"
SEED = 112734
BASE = ("typed", "field", "swapped", "omitted")
BOOKS = BASE + ("both", "clean-projection", "noisy-projection", "clean-camera", "noisy-camera")


def reference_group(articles, keys):
    _, roster, queue, emissions, _ = old.review.confirmed(run.CONTROL, run.OLD_CHECK)
    assert roster == articles
    stored = read(old.OUT)
    assert sha(old.OUT) == run.OLD_RESULT and stored["script"] == sha(old.HERE)
    lines = list(old.scores(queue, roster, emissions, keys))
    assert old.tabulate(lines, "field") == stored["effects"]
    return [z for z in lines if z["arm"] in (BOOKS if z["task"] == "read" else BASE)]


def interval(deltas):
    values = np.asarray(deltas, dtype=float)
    n = len(values)
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = values[rng.integers(n, size=(10000, n))].mean(1)
    return dict(
        n=n,
        delta=float(values.mean()),
        ci=np.quantile(samples, [0.025, 0.975]).tolist(),
        gain=int((values > 0).sum()),
        loss=int((values < 0).sum()),
    )


def comparisons(reading):
    pairs = [("mean", "hard"), ("segmented", "typed")]
    for method in run.WAYS:
        pairs.extend((method, k) for k in ("typed", "segmented", "field", method + "-swapped"))
        if reading:
            pairs.extend([(method + "-both", method), (method + "-both", "both")])
            for v in run.inputs.FORMATS:
                pairs.extend([(method + "-" + v, v + "-camera"), (method + "-" + v, v + "-projection")])
    return pairs


def table(lines):
    blocks = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in lines:
        k = r["task"] + "/" + r["lang"]
        blocks[k][r["arm"]][r["unit"]].append(r)
        if r["task"] == "translate":
            blocks[k + "/" + r["source"]][r["arm"]][r["unit"]].append(r)
    results = {}
    for tag, groups in blocks.items():
        reading = tag.startswith("read/")
        assert set(groups) == set((BOOKS + run.READ) if reading else (BASE + run.MATS))
        units = sorted(groups["typed"])
        scores = {}
        summary = {}
        for name, m in groups.items():
            assert sorted(m) == units
            rows = [r for u in units for r in m[u]]
            assert all([row["number"] for row in m[u]] == ([0, 1] if reading else [0]) for u in units)
            scores[name] = np.array(
                [int(all(a["exact"] for a in m[u])) if reading else m[u][0]["chrf"] for u in units]
            )
            stats = {
                k: sum(r[k] for r in rows)
                for k in ("eos", "missing", "truncated", "valid", "nonempty", "exact")
            }
            if reading:
                stats.update({k: sum(r[k] for r in rows) for k in ("literal", "companion", "verbatim")})
                stats.update(both=int(scores[name].sum()), f1=sum(r["f1"] for r in rows) / len(rows))
            else:
                stats.update({k: sum(r[k] for r in rows) / len(rows) for k in ("chrf", "donor")})
            summary[name] = dict(n=len(rows), **stats)
        results[tag] = dict(
            units=len(units),
            arms=summary,
            contrasts={a + "_vs_" + b: interval(scores[a] - scores[b]) for a, b in comparisons(reading)},
        )
    return results


def qualify(t):
    checks = {}
    for a in run.WAYS:
        tests = {}
        for lang in ("en", "zh"):
            qa = t["read/" + lang]["arms"]
            tr = t["translate/" + lang]["arms"]
            tests.update(
                {
                    lang + "-reading": qa[a]["both"] >= qa["field"]["both"] - 3,
                    lang + "-translation": tr[a]["chrf"] >= tr["field"]["chrf"] - 0.02,
                    lang + "-questions": qa[a]["both"] > qa[a + "-swapped"]["both"],
                    lang + "-source": tr[a]["chrf"] > tr[a + "-swapped"]["chrf"],
                }
            )
        checks[a] = dict(passed=all(tests.values()), tests=tests)
    choice = next((a for a in run.WAYS if checks[a]["passed"]), None)
    return dict(checks=checks, option=choice, change_default=False)


def visual(codec, rows, slots):
    by = defaultdict(Counter)
    lines = {r["packet"]: r for r in slots}

    def count(key, address, target):
        totals = by[key]
        labels = codec.encode(target)
        expected = target.encode()
        totals.update(sources=1, reference=len(labels), bytes=len(expected), cells=len(target))
        if not address:
            totals.update(missing=1, edit=len(labels), byte_edit=len(expected))
            return
        doc = lines[address]
        hyp = doc["top"]
        raw = b"".join(codec.vocabulary[i] for i in hyp)
        totals.update(
            hyp=len(hyp),
            physical=len(doc["counts"]),
            edit=Levenshtein.distance(labels, hyp),
            byte_edit=Levenshtein.distance(expected, raw),
            same=int(labels == hyp),
            identical_bytes=int(expected == raw),
            same_length=int(len(labels) == len(hyp)),
        )
        try:
            raw.decode()
            totals.update(valid=1)
        except UnicodeDecodeError:
            pass
        if key.endswith("/print") or key.endswith("/question"):
            c = np.bincount([i for i, _ in codec.project(target).spans], minlength=len(target))
            assert len(doc["counts"]) == len(c)
            f = np.asarray(doc["counts"]) != c
            totals.update(incorrect_sizes=int(f.sum()), count_exact=int(not f.any()))

    for r in rows:
        prefix = r["task"] + "/" + r["lang"]
        count(prefix + "/print", r["print"], r["source"])
        if r["task"] == "read":
            for i, key in enumerate(r["ask"]):
                count(prefix + "/question", key, r["questions"][i])
            for key, d in r["camera"].items():
                count(prefix + "/" + key, d["file"], r["source"])
    return {k: dict(v) for k, v in sorted(by.items())}


def main(pin, check_pin):
    start = perf_counter()
    unit = cpu()
    if OUT.exists() or ANSWERS.exists():
        raise FileExistsError("Preserve original results")
    _, articles, queue, replies, slots = check.confirmed(pin, check_pin)
    codec, _ = run.lexicon()
    perception = visual(codec, articles, slots)
    truth = old.reference(articles)
    controls = reference_group(articles, truth)
    lines = list(old.scores(queue, articles, replies, truth)) + controls
    measures = table(lines)
    decision = qualify(measures)
    record = save_rows(ANSWERS, lines)
    write(
        OUT,
        dict(
            freeze=pin,
            confirmation=check_pin,
            script=sha(HERE),
            seed=SEED,
            control=run.OLD_RESULT,
            visual=perception,
            grades=record,
            rows=len(lines),
            performance=measures,
            decision=decision,
            cost=receipt(unit, start),
        ),
    )
    print(sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
