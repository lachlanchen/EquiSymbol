"""Recompute held decisions, counts and intervals from the two public editions."""

import math
import sys
from collections import Counter
from unicodedata import normalize

import numpy as np
import pyarrow.parquet as pq
from . import source, study as s
from .study import c, W


def grade(answers, generation, is_text):
    def clean(x):
        return " ".join(normalize("NFKC", x).casefold().split())

    key = clean(generation["text"] or "")
    if not generation["valid"] or not key:
        return 0
    flags = [clean(a or "") == key for a in answers]
    if not is_text:
        return 10 * int(any(flags))
    n = sum(flags)
    return round(sum(min(3, n - int(t)) / 3 for t in flags))


def raw_choices(measurement, variant, tree):
    def fields(v):
        return v["decisions"] + ([] if variant == "blind" else v[variant])

    def predict(model, x):
        if len(x) != model["width"]:
            raise RuntimeError("Check feature projection")
        v = model["base"]
        for layer in model["layers"]:
            k, t, left, right, w = layer[0]
            while k >= 0:
                k, t, left, right, w = layer[(left, right)[int(x[k] > t)]]
            v += w
        return v

    initial = measurement["first"]
    start = measurement["features"] + fields(initial)
    hi = predict(tree["detail"], start)
    lo = predict(tree["local"], start)
    request = (
        ("detail" if hi >= lo else "local")
        if max(hi, lo) > tree["threshold"]
        else "first"
    )
    new = measurement[request]
    question = measurement["choices"][variant]
    if [hi, lo] != [question["values"]["detail"], question["values"]["local"]]:
        raise AssertionError
    redo = None
    if any(initial["answer"][k] != new["answer"][k] for k in ("visible", "stop")):
        diff = [a - b for a, b in zip(fields(new), fields(initial), strict=True)]
        redo = predict(
            tree["check"], [float(request == "local")] + start + fields(new) + diff
        )
    keep = redo is None or redo <= 0
    answer = "first" if keep else request
    assert redo == question["revision"] and question["accept"] != keep
    assert (answer, request) == (question["final"], question["action"])
    return answer, request


def originals():
    val = c.orjson.loads((source.f.DATA / "TextVQA_0.5.1_val.json").read_bytes())[
        "data"
    ]
    answers = {("text", r["question_id"]): (r["question"], r["answers"]) for r in val}
    for i, filename in enumerate(source.fetch.paths()):
        num = 0
        for b in pq.ParquetFile(W / filename).iter_batches(
            columns=["question", "answers", "type"], batch_size=64, use_threads=False
        ):
            for r in b.to_pylist():
                task = r["type"].split()
                if (
                    len(task) == 3
                    and task[0] in ("cognition", "reasoning")
                    and task[1] == "VQA"
                    and task[2] in ("en", "cn")
                ):
                    answers[task[2], i, num] = (r["question"], r["answers"] or [])
                num += 1
    if len(answers) != 7000:
        raise AssertionError
    return answers


def bootstrap(table, photos, seed):
    groups = {}
    for z, p in zip(table, photos, strict=True):
        if p not in groups:
            groups[p] = []
        groups[p].append(z)
    counts = [groups[k] for k in sorted(groups)]
    x = np.asarray(
        [np.sum(cols, 0).tolist() + [len(cols)] for cols in counts], np.int64
    )
    n = len(x)
    rng = np.random.default_rng(seed)
    sums = []
    for i in range(100):
        ix = rng.integers(n, size=(100, n))
        frequency = np.array([np.bincount(t, minlength=n) for t in ix])
        part = frequency @ x
        sums.append((part[:, 0, None] - part[:, 1:-1]) / (10 * part[:, -1, None]))
    matrix = np.sort(np.vstack(sums), 0)

    def quantile(q):
        t = (matrix.shape[0] - 1) * q
        j = math.floor(t)
        return matrix[j] + (matrix[j + 1] - matrix[j]) * (t - j)

    return np.stack([quantile(0.025), quantile(0.975)]).T


def reading_time(name, r, chosen):
    parts = [r["question_s"]]
    if name == "detail":
        parts.append(r["detail"]["reading_s"])
    else:
        parts.append(r["first"]["reading_s"])
        if name != "first":
            parts.append(r["observe_s"])
            if name == "local":
                parts.append(r["local"]["reading_s"])
            else:
                act = r["choices"]["full" if name == "unchecked" else name]
                parts.append(act["choose_s"])
                if chosen != "first":
                    parts.append(r[chosen]["reading_s"])
                    if name != "unchecked":
                        parts.extend([r[chosen]["match_s"], act["check_s"]])
    return math.fsum(parts)


def one_panel(tag, ledger, previous, observations, bank, trees, seed):
    expected = previous["results"][tag]
    inputs = source.load(tag, source.evidence(observations["population"]))
    replies = s.records("read", tag, observations, inputs)
    grades = c.consume(W / (tag + ".grades.jsonl.gz"), previous["files"][tag])
    times = {v: [] for v in s.COMPARE}
    table = []
    complete = Counter()
    for r, q, line in zip(replies, inputs, grades, strict=True):
        address = (tag, q["id"]) if tag == "text" else (tag, q["file"], q["offset"])
        text, refs = bank.pop(address)
        assert text == q["question"] and line["reference"] == s.code(refs)
        assert (
            r["input"] == s.identity(q)
            and line["photo"] == q["rgb"]
            and line["ordinal"] == q["ordinal"]
        )
        ledger.append(s.code(r))
        vals = []
        if r["error"] is None:
            decisions = {m: raw_choices(r, m, t) for m, t in trees.items()}
            j = decisions["full"][1]
            decisions["unchecked"] = (j, j)
        for method in s.COMPARE:
            cell = line["answered"][method]
            if r["error"] is not None:
                assert cell["name"] == "failed"
                seconds = 0.0
                pts = 0
            else:
                name, what = decisions.get(method, (method, method))
                assert name == cell["name"] and what == cell["action"]
                answer = r[name]["answer"]
                pts = grade(refs, answer, tag == "text")
                seconds = reading_time(method, r, what)
                complete[method] += answer["valid"]
            assert (
                abs(seconds - cell["seconds"]) < 1e-9
                and cell["units"] == pts
                and cell["hit"] == bool(pts)
            )
            vals.append(pts)
            times[method].append(seconds)
        table.append(vals)
    intervals = bootstrap(table, [q["rgb"] for q in inputs], seed)
    x = np.array(table)
    drift = 0.0
    for i, method in enumerate(s.COMPARE):
        stats = expected["counts"][method]
        assert stats["units"] == x[:, i].sum() and stats["hit"] == np.count_nonzero(
            x[:, i]
        )
        assert stats["valid"] == complete[method]
        drift = max(
            drift, abs(stats["mean_s"] - math.fsum(times[method]) / len(inputs))
        )
        if i:
            pair = expected["paired"][method]
            dif = x[:, 0] - x[:, i]
            assert pair["better"] == np.count_nonzero(dif > 0) and pair[
                "worse"
            ] == np.count_nonzero(dif < 0)
            drift = max(
                drift, max(np.abs(np.asarray(pair["interval"]) - intervals[i - 1]))
            )
    if drift > 1e-10:
        raise ValueError("Different interval or mean time")
    return dict(
        n=len(inputs),
        units=dict(zip(s.COMPARE, x.sum(0).tolist())),
        drift=drift,
        means={k: math.fsum(v) / len(v) for k, v in times.items()},
        intervals=intervals.tolist(),
    )


def main(pin):
    t = s.start("recount")
    report = s.read("result", pin)
    receipt = s.read("sealed", report["sealed"])
    observations = s.read("read", receipt["read"])
    fit = s.read("fit", receipt["fit"])
    trees = {
        k: c.read(s.policy.DIR / (k + ".json"), h) for k, h in fit["files"].items()
    }
    trees["blank"] = trees["full"]
    # Verify every receipt again before re-opening either answer edition.
    for tag in s.HELD:
        for block in observations["parts"][tag]:
            c.check(s.part("read", tag, block["first"]), block["file"])
    source.verify()
    bank = originals()
    checks = {}
    for j, k in enumerate(("text", "en", "cn")):
        ledger = []
        checks[k] = one_panel(k, ledger, report, observations, bank, trees, 1200450 + j)
        assert s.code(ledger) == receipt["checks"][k]["digest"]
        print(k, checks[k]["units"], flush=True)
    assert not bank
    b = report["bindings"] | c.pins([s.path("result"), s.R / "independent.py"])
    tests = [p["intervals"][i][0] for p in checks.values() for i in (3,)]
    paired = all(
        p["intervals"][4][0] >= -0.01 and p["means"]["full"] < p["means"]["detail"]
        for p in checks.values()
    )
    assert (min(tests) > 0 and paired) == report["decision"]["general"]
    assert (
        all(p["intervals"][0][0] > 0 for p in checks.values())
        == report["decision"]["checking"]
    )
    assert (
        all(p["intervals"][2][0] > 0 for p in checks.values())
        == report["decision"]["correspondence"]
    )
    s.save(t, "recount", b, result=pin, checks=checks, decision=report["decision"])


if __name__ == "__main__":
    main(*sys.argv[1:])
