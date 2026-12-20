"""Classify complete free replies. The test answers are read only after all seven releases."""

from collections import defaultdict, Counter
import sys
import numpy as np

from . import messages as m, science, sources, retention, closure, project as p
from .download import R, E, W, paths, c, SEED
from .free import TEST, ARMS, EDITION


def receipt_labels(split):
    from pyarrow.parquet import ParquetFile

    if split not in sources.HOLD:
        raise ValueError(split)
    j = 0
    for file in paths(split):
        for rec in (
            ParquetFile(file)
            .read(columns=["ground_truth"], use_threads=False)
            .to_pylist()
        ):
            total = m.readable_total(c.orjson.loads(rec["ground_truth"]))
            yield f"{split}/{j}", [total] if total else []
            j += 1
    assert j == 100


def exam_labels(cases):
    from pyarrow.parquet import ParquetFile

    data = (
        ParquetFile(c.check(science.TEST, science.HASH))
        .read(
            columns=[
                "question",
                "correct_answer",
                "distractor1",
                "distractor2",
                "distractor3",
            ],
            use_threads=False,
        )
        .to_pylist()
    )
    for r in cases:
        if r["task"] != "exam":
            continue
        for case in r["pages"]:
            i = int(case["id"].split("/")[1])
            x = data[i]
            q = x["question"].strip()
            answers = science.option_order(q, science.visible_choices(x))
            rows = [f"{ch}. {word}" for ch, word in zip("ABCD", answers, strict=True)]
            assert c.digest("\n".join([q, "", *rows])) == case["surface"]
            letters = [
                k
                for k, w in zip("ABCD", answers, strict=True)
                if w == x["correct_answer"].strip()
            ]
            yield case["id"], letters if len(letters) == 1 else []


def truth(cases):
    edition = c.closed("freeze.json", EDITION)
    old = c.closed("panel.json", edition["panel"])
    assert edition["panel"] == c.sha(c.E / "panel.json")
    index = c.consume(
        c.W / "references.jsonl.gz", old["private"]["references.jsonl.gz"]
    )
    labels = {row["id"]: row["answers"] for row in index}
    for tag in sources.HOLD:
        labels.update(receipt_labels(tag))
    labels.update(exam_labels(cases))
    return {x["id"]: labels[x["id"]] for r in cases for x in r["pages"]}


def matches(value, refs):
    return bool(value) and value in refs


def judge(rec, refs):
    y = m.lines(rec["text"] or "")
    complete = rec["valid"]
    assert complete == (rec["text"] is not None and rec["stop"] in c.STOP)
    n = len(refs)
    legal = bool(complete and len(y) == n)
    exact = [legal and matches(y[j], a) for j, a in enumerate(refs)]
    field = [
        legal and matches(m.digits(y[j]), {m.digits(v) for v in a})
        for j, a in enumerate(refs)
    ]
    # Also measure content at a fixed slot when a subsequent line is missing.
    fixed = [
        bool(complete and j < len(y) and matches(y[j], a)) for j, a in enumerate(refs)
    ]
    reverse = bool(
        n == 2
        and legal
        and all(refs)
        and refs[0].isdisjoint(refs[1])
        and all(matches(a, b) for a, b in zip(y, reversed(refs), strict=True))
    )
    return dict(
        correct=all(exact),
        digits=all(field),
        slots=exact,
        located=fixed,
        reversed=reverse,
        lines=len(y),
        complete=complete,
        blank=not y,
        omitted=len(y) < n,
        extra=len(y) > n,
        valid_lines=legal,
        stop=rec["stop"],
        shape=rec["visible"],
        glyphs=rec["size"],
        steps=len(rec["feedback"]),
    )


def quartet(outcomes):
    if len(outcomes) == 1:
        return dict(
            all_correct=outcomes[0]["correct"],
            all_digits=outcomes[0]["digits"],
            trials=outcomes,
        )
    if len(outcomes) != 4:
        raise ValueError("All four presentations are required")
    a, b, d, e = (x["shape"] for x in outcomes)
    return dict(
        all_correct=all(x["correct"] for x in outcomes),
        all_digits=all(x["digits"] for x in outcomes),
        change_image=int(a != d) + int(b != e),
        change_request=int(a != b) + int(d != e),
        same_both=int(a == e) + int(b == d),
        equivariant=(a == e and b == d and a != b),
        trials=outcomes,
    )


def score_row(r, targets, rows):
    refs = [
        {m.normalize(a) for a in targets[x["id"]] if m.normalize(a)} for x in r["pages"]
    ]
    pair = r["section"] == "pair"
    variants = m.DIRECTIONS if pair else ((0, 0),)
    counts = {}
    for arm in ARMS:
        group = []
        for x, v in variants:
            reply = rows[arm][f'{r["index"]}/{x}{v}', "inline"]
            group.append(judge(reply, m.ordered(refs, x, v) if pair else refs))
        counts[arm] = quartet(group)
    eligible = (
        all(refs)
        and all(len(k) == 1 for k in refs)
        and (not pair or refs[0].isdisjoint(refs[1]))
    )
    return dict(
        **sources.public(r), gradeable=all(refs), distinct=eligible, counts=counts
    )


def paired(x, y):
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if not d.size or d.ndim != 1 or len(x) != len(y):
        raise ValueError("Unpaired scores")
    gen = np.random.Generator(np.random.PCG64(SEED))
    bounds = np.percentile(
        d[gen.integers(0, len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5]
    )
    return dict(
        n=len(d),
        estimate=float(d.mean()),
        lower=float(bounds[0]),
        upper=float(bounds[1]),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        unchanged=int((d == 0).sum()),
    )


def compare(vectors):
    return {
        a + "-" + b: paired(vectors[a], vectors[b])
        for a, b in (("regular", "predict"), ("fork", "predict"), ("fork", "regular"))
    }


def arm_totals(out, section, amounts):
    group = [k for t in out for k in t["trials"]]
    main = dict(
        complete_groups=sum(t["all_correct"] for t in out),
        calls=len(group),
        exact=sum(t["correct"] for t in group),
        reversed=sum(t["reversed"] for t in group),
        clean=sum(t["complete"] for t in group),
        stops=Counter(t["stop"] for t in group),
        length=Counter(str(t["lines"]) for t in group),
        glyphs=sum(t["glyphs"] for t in group),
        decisions=sum(t["steps"] for t in group),
        exact_by_slot=list(map(sum, zip(*(t["slots"] for t in group), strict=True))),
        exact_at_position=list(
            map(sum, zip(*(t["located"] for t in group), strict=True))
        ),
        **{
            k: sum(t[k] for t in group)
            for k in ("blank", "omitted", "extra", "valid_lines")
        },
    )
    if section == "pair":
        main.update(
            **{
                k: sum(t[k] for t in out)
                for k in ("change_image", "change_request", "same_both", "equivariant")
            }
        )
        main["presentations"] = [
            sum(t["trials"][i]["correct"] for t in out) for i in range(4)
        ]
    if amounts:
        main.update(
            digit_replies=sum(t["digits"] for t in group),
            digit_groups=sum(t["all_digits"] for t in out),
        )
    return main


def table(items):
    task, section = items[0]["task"], items[0]["section"]
    assert all((x["task"], x["section"]) == (task, section) for x in items)
    frame = defaultdict(list)
    for j, x in enumerate(items):
        frame[x["cluster"]].append(j)
    metrics, primary, joint, digits = {}, {}, {}, {}
    for arm in ARMS:
        out = [r["counts"][arm] for r in items]
        primary[arm] = [
            sum(out[i]["all_correct"] for i in ids) / len(ids) for ids in frame.values()
        ]
        joint[arm] = [int(x == 1) for x in primary[arm]]
        digits[arm] = [
            sum(out[i]["all_digits"] for i in ids) / len(ids) for ids in frame.values()
        ]
        record = arm_totals(out, section, task in sources.HOLD)
        record["all_in_family"] = sum(joint[arm])
        record["fraction"] = sum(primary[arm]) / len(frame)
        metrics[arm] = record
    changes = {}
    for a, b in (("regular", "predict"), ("fork", "predict"), ("fork", "regular")):
        changes[a + "-" + b] = Counter(
            str(int(x["counts"][b]["all_correct"]))
            + str(int(x["counts"][a]["all_correct"]))
            for x in items
        )
    result = dict(
        items=len(items),
        unique=len(frame),
        gradeable=sum(x["gradeable"] for x in items),
        distinct=sum(x["distinct"] for x in items),
        arms=metrics,
        primary=compare(primary),
        complete=compare(joint),
        transitions=changes,
    )
    if task in sources.HOLD:
        result["digits"] = compare(digits)
    return result


def summaries(rows):
    bins = defaultdict(list)
    for row in rows:
        prefix = row["task"] + "/" + row["section"]
        bins[prefix].append(row)
        bins[prefix + "/" + row["language"]].append(row)
        for k in ("gradeable", "distinct"):
            if row["task"] in sources.HOLD and row[k]:
                bins[prefix + "/" + k].append(row)
    return {k: table(group) for k, group in bins.items()}


def decision(results, stability):
    def both(tag):
        return all(
            results[key + "/pair"]["primary"][tag]["lower"] > 0 for key in sources.HOLD
        )

    narrow = {arm: both(arm + "-predict") for arm in ARMS[1:]}
    predictive = both("fork-regular")
    travel = {
        arm: all(
            results[key + "/pair"]["primary"][arm + "-predict"]["estimate"] > 0
            for key in ("reading", "book")
        )
        for arm in ARMS[1:]
    }
    passed = {
        arm: narrow[arm] and travel[arm] and stability[arm]["passed"]
        for arm in ARMS[1:]
    }

    def choose(ok):
        if ok["fork"] and (predictive or not ok["regular"]):
            return "fork"
        return "regular" if ok["regular"] else None

    return dict(
        primary=narrow,
        additional_prediction=predictive,
        transfer=travel,
        retained={k: v["passed"] for k, v in stability.items()},
        all_conditions=passed,
        scope_limited=choose(narrow),
        eligible_for_general_review=choose(passed),
    )


def run(pin, ordinary, pages):
    clock = c.start()
    path = E / "result.json"
    if path.exists():
        raise FileExistsError(path)
    meta = closure.closed(pin)
    index = p.meta(meta["inputs"])
    records = retention.outputs(meta, TEST)
    cases, _ = sources.inputs(index["sources"], "held")
    expected = {(r["id"], "inline") for r in p.presentations(cases)}
    assert len(records) == 3 and all(set(z) == expected for z in records.values())
    targets = truth(cases)
    scores = [score_row(r, targets, records) for r in cases]
    results = summaries(scores)
    for split in sources.HOLD:
        assert results[split + "/single"]["unique"] == 100
        assert (
            results[split + "/pair"]["unique"]
            == sources.read(index["sources"])["held"]["statistics"][split]["pairs"]
        )
    print(
        "paired",
        {
            k: {arm: y["complete_groups"] for arm, y in v["arms"].items()}
            for k, v in results.items()
            if k.count("/") == 1
        },
        flush=True,
    )
    summary, everyday, single = retention.compare(meta, ordinary, pages)
    action = decision(results, summary["checks"])
    hashes = {}
    for name, x in [("rows", scores), ("everyday", everyday), ("single", single)]:
        target = W / (name + ".jsonl.gz")
        if target.exists():
            raise FileExistsError(target)
        hashes[name] = c.rows(target, x)
        assert list(c.consume(target, hashes[name])) == x
    references = {
        str(E / "freeze.json"): pin,
        str(c.E / "result.json"): pages,
        str(retention.selection.E / "result.json"): ordinary,
        **c.pins(
            [
                R / "retention.py",
                R / "scoring.py",
                "research/parallel_reading/retention.py",
                "research/parallel_reading/analysis.py",
                "research/visual_retention/report.py",
                c.R / "grade.py",
            ]
        ),
    }
    c.verify(references)
    output = dict(
        bindings=references,
        freeze=pin,
        primary="pair/fraction",
        weights=meta["weights"],
        sources=index["sources"],
        receipts=hashes,
        results=results,
        retention=summary,
        decision=action,
        cost=c.cost(clock),
    )
    print(c.save(path, output), action, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
