"""Independent arithmetic on every source and decision in the predictive-ink study.

Keep the same MMF text normalizer. Use integer tenths for voting and a
second resampling implementation. Repeat the retained-task scoring from
the earlier independent scorer, without selecting the best model.
"""

from collections import Counter, defaultdict
from io import BytesIO
from PIL import Image
import math
import sys

import numpy as np
import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ink
from research.visual_dialogue import common as c, controls as old
from . import study as s, emit, edition, audit, assess

NAMES = s.ARMS
PHOTO, TYPED = s.MODES


def fraction_counts(normalize, people, prediction):
    if prediction is None:
        return 0, 0
    proposed = normalize(prediction)
    agreements = [int(proposed == normalize(a)) for a in people]
    hits = sum(agreements)
    if len(agreements) != 10:
        raise ValueError("Expected ten anonymous votes")
    thirds = sum(min(3, hits - drop) for drop in agreements)
    assert thirds % 3 == 0
    return hits, thirds // 3


def original():
    for file in edition.shards():
        rows = pq.ParquetFile(file).iter_batches(
            batch_size=32,
            use_threads=False,
            columns=["image", "question_id", "image_id", "question", "answers"],
        )
        for batch in rows:
            yield from batch.to_pylist()


def images(rows, db):
    normalize = assess.evaluator().answer_processor
    result = []
    for i, (r, case) in enumerate(zip(rows, original(), strict=True)):
        raw = case["image"]["bytes"]
        with Image.open(BytesIO(raw)) as file:
            if getattr(file, "n_frames", 1) > 1:
                assert file.format == "MPO" and file.tell() == 0
                image = ink.visual_hash(file.copy().convert("RGB"))
            else:
                image = ink.visual_hash(ink.photo(raw))
        assert i == r["row"] and case["question_id"] == r["id"] and image == r["photo"]
        scores = []
        for arm in NAMES:
            for view in s.MODES:
                rec = db[arm][i, view]
                assert rec["id"] == r["id"] and rec["images"][0] == image
                q = rec["record"]
                tag = r["scores"][arm][view]
                hits, tenths = fraction_counts(normalize, case["answers"], q["text"])
                ok = (
                    q["text"] is not None
                    and len(q["text"].strip()) > 0
                    and q["stop"] in ("stop", "close")
                )
                credit = tenths if ok else 0
                assert tag["stop"] == q["stop"] and tag["visible"] == q["visible"]
                assert (
                    tag["decisions"] == len(q["feedback"])
                    and tag["matched"] == hits
                    and tag["glyphs"] == q["size"]
                )
                assert tag["usable"] == ok and tag["unreadable"] == (q["text"] is None)
                assert tag["blank"] == (not (q["text"] or "").strip())
                assert (
                    abs(credit - 10 * tag["primary"]) < 1e-12
                    and abs(tenths - 10 * tag["mmf"]) < 1e-12
                )
                scores.append(credit)
        result.append((image, scores, r["clean"]))
    return result


def intervals(rows, draws=10000):
    by = {}
    counts = []
    sums = []
    for photo, scores, _ in rows:
        idx = by.setdefault(photo, len(by))
        if idx == len(counts):
            counts.append(0)
            sums.append(np.zeros(len(scores), dtype=np.int64))
        counts[idx] += 1
        sums[idx] += scores
    data = np.column_stack((counts, sums))
    n = len(data)
    rng = np.random.default_rng(1200413)
    parts = []
    for i in range(0, draws, 61):
        index = rng.integers(0, n, (min(61, draws - i), n))
        totals = data[index].sum(axis=1)
        parts.append(totals[:, 1:] / (10 * totals[:, 0:1]))
    return n, np.concatenate(parts)


def test_table(rows, table):
    assert len(rows) == table["questions"]
    n, boot = intervals(rows)
    assert n == table["photos"]
    scores = np.asarray([x[1] for x in rows])
    keys = {
        (a, b): i * 2 + j for i, a in enumerate(NAMES) for j, b in enumerate(s.MODES)
    }
    for (a, v), i in keys.items():
        vals = scores[:, i]
        metric = table["metrics"][a][v]
        assert (
            np.sum(vals == 10) == metric["perfect"]
            and np.sum(vals > 0) == metric["nonzero"]
        )
        assert abs(np.mean(vals) / 10 - metric["mean"]) < 1e-13
    err = 0
    checked = {}
    for key, t in table["paired"].items():
        left, right = key.split("/")
        if "-" in left:
            a, b = left.split("-")
            i, j = keys[(a, right)], keys[(b, right)]
        else:
            v, w = right.split("-")
            i, j = keys[(left, v)], keys[(left, w)]
        delta = scores[:, i] - scores[:, j]
        assert [int(np.sum(c)) for c in (delta > 0, delta < 0, delta == 0)] == [
            t[z] for z in ("wins", "losses", "ties")
        ]
        limits = np.quantile(boot[:, i] - boot[:, j], [0.025, 0.975])
        err = max(
            err,
            abs(delta.mean() / 10 - t["mean"]),
            abs(limits[0] - t["lower"]),
            abs(limits[1] - t["upper"]),
        )
        checked[key] = float(limits[0])
    assert len(checked) == 16 and err < 1e-12
    return dict(
        photos=n,
        questions=len(rows),
        comparisons=len(checked),
        max_interval_error=float(err),
    )


def legacy(ledger, db):
    file = "references.jsonl.gz"
    handle = c.closed("panel.json", s.CASES)["private"][file]
    labels = c.consume(c.W / file, handle)
    groups = defaultdict(list)
    count = 0
    for i, (case, ref, seal) in enumerate(
        zip(c.roster(s.CASES), labels, ledger, strict=True)
    ):
        task = case["task"]
        assert case["id"] == ref["id"] == seal["id"]
        gold = {old.normalized(task, y) for y in ref["answers"]}
        result = {}
        for arm in NAMES:
            for view in old.views(task):
                reply = db[arm][i, view]
                assert reply["id"] == case["id"]
                q = reply["record"]
                text = old.normalized(task, q["text"])
                exact = q["valid"] and text in gold
                value = float(exact)
                if q["valid"] and task == "wmt22":
                    (only,) = gold
                    value = old.translation(text, only)
                fixed = seal["scores"][arm][view]
                assert math.isclose(value, fixed["score"], rel_tol=0, abs_tol=1e-14)
                assert (fixed["exact"], fixed["output"], fixed["clean"]) == (
                    exact,
                    q["visible"],
                    q["valid"],
                )
                result[arm, view] = dict(raw=q, hit=exact, text=text, value=value)
                count += 1
        item = dict(case=case, out=result, gold=gold)
        key = task + "/" + case["subset"]
        groups[key].append(item)
        if task in old.PAIRS:
            groups[task].append(item)
        if task == "reading":
            groups[task + "/" + case["language"]].append(item)
        if task == "wmt22":
            groups[key + "/" + case["genre"]].append(item)
    assert count == 13084
    return count, groups


def check_retention(groups, report):
    assert set(groups) == set(report)
    tested = 0
    paired = 0
    detail = {}
    for name, rows in groups.items():
        task = rows[0]["case"]["task"]
        mem = defaultdict(list)
        for item in rows:
            mem[item["case"]["family"]].append(item)
        tab = report[name]
        assert len(rows) == tab["n"] and len(mem) == tab["families"]
        scores = {}
        for m in NAMES:
            for v in old.views(task):
                scores[m, v] = old.test_view(task, mem, m, v, tab["metrics"][m][v])
                tested += 1
        for pair, rec in tab["paired"].items():
            m, v = pair.split("/")
            if "-" in m:
                a, b = m.split("-")
                delta = scores[a, v] - scores[b, v]
            else:
                a, b = v.split("-")
                delta = scores[m, a] - scores[m, b]
            old.match(old.ci(delta), rec)
            paired += 1
        if name in old.PAIRS:
            detail[name] = {
                m: dict(
                    Counter(
                        key
                        for group in mem.values()
                        for key, value in old.assay(group, m).items()
                        for _ in range(value)
                    )
                )
                for m in NAMES
            }
    return dict(metrics=tested, intervals=paired, paired=detail)


def main(pin):
    stage = "recount"
    begin = s.begin(stage, cuda=False)
    report = s.read("result", pin)
    closed = s.read("sealed", report["sealed"])
    assert closed["cases"] == 53084
    out = {k: {} for k in emit.STUDIES}
    for sub, arm, rows in audit.records(closed["emissions"], pictures=False):
        pool = {(row["row"], row["view"]): row for row in rows}
        assert len(pool) == (s.N * 2 if sub == emit.SCENES else s.PREVIOUS)
        out[sub][arm] = pool
    # Only at authenticated closure may we open annotations.
    prior, record = assess.BREADTH, assess.LEDGER
    answer = images(c.consume(record, report["files"][record.name]), out[emit.SCENES])
    full = test_table(answer, report["transfer"])
    remaining = [r for r in answer if r[2]]
    clean = (
        test_table(remaining, report["clean"])
        if len(answer) != len(remaining)
        else full
    )
    n, groups = legacy(
        c.consume(prior, report["files"][prior.name]), out[emit.RETENTION]
    )
    check = check_retention(groups, report["retention"])
    assert n + 8 * len(answer) == 53084
    checks = report["transfer"]["paired"]
    conditions = [checks[f"ink-{m}/photograph"]["lower"] > 0 for m in NAMES[:-1]]
    conditions.extend(
        checks[f"ink-{m}/typed"]["lower"] >= -0.01 for m in ("answer", "original")
    )
    decision = report["decision"]
    assert all(conditions) == decision["transfer"]
    kept = {
        k: report["retention"][k]["paired"]["ink-answer/photograph"]["mean"] >= limit
        for k, limit in (
            ("reading", -0.02),
            ("book", -0.02),
            ("wmt22/en-zh", -0.01),
            ("wmt22/zh-en", -0.01),
        )
    }
    assert kept == decision["retained"]
    assert (all(conditions) and all(kept.values())) == decision["eligible"]
    bound = report["bindings"] | c.pins(
        [s.R / "recount.py", s.path("result"), c.R / "controls.py"]
    )
    s.publish(
        stage,
        begin,
        bound,
        full=full,
        clean=clean,
        earlier=check,
        matched=53084,
        result=pin,
        independent="Integer tenths and direct image resampling. Shared edition, text canonicalisation and stored geometry.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
