"""Paired tests of free written answers and the original text assistant."""

from __future__ import annotations
from collections import defaultdict
from time import perf_counter
import math
import sys
import numpy as np
from radial import stream_selection_base as prior
from research import read_stream_written_answers as reader, grade_stream_replies as old
from research import stream_written_cases as plan
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

STOCK = "74514c4022f25f3d9b2c8d3725bdb0b6e4d8dca1136506780e4ea637b0c83f6c"
FROZEN = "61c38ae91ff0353e7074744419b3f33d2f15d6d2473943bbf0ca41ae764c7200"
RESULT = plan.PUBLIC / "ordinary-results.json"
LEDGER = plan.PUBLIC / "ordinary-grades.jsonl.gz"
CODE = (
    "research/score_stream_written_answers.py",
    "research/grade_stream_replies.py",
    "research/native_transfer.py",
    "research/emit_stream_replies.py",
)
SEED = 8122954
TRIALS = 10000


def interval(units, x, y=None, *, seed=SEED, draws=TRIALS):
    """Resample whole clusters, with their realized sizes in each denominator."""
    z = np.asarray(x, dtype=np.float64)
    if y is not None:
        if len(y) != len(z):
            raise ValueError("Unpaired statistic")
        z = z - np.asarray(y, dtype=np.float64)
    if z.shape != (len(units),) or not np.isfinite(z).all():
        raise ValueError("Invalid difference")
    if not len(z):
        return None
    table = dict.fromkeys(units, 0)
    for i, k in enumerate(table):
        table[k] = i
    m = len(table)
    indices = np.array([table[k] for k in units])
    size = np.bincount(indices)
    total = np.bincount(indices, weights=z)
    gen = np.random.Generator(np.random.PCG64(seed))
    if np.all(z == z[0]):
        ci = [float(z[0]), float(z[0])]
    else:
        values = []
        for start in range(0, draws, 256):
            block = gen.integers(0, m, (min(256, draws - start), m))
            values.extend(total[block].sum(1) / size[block].sum(1))
        ci = np.quantile(values, [0.025, 0.975]).tolist()
    return dict(
        n=len(z),
        units=m,
        delta=float(z.mean()),
        interval=ci,
        positive=int((z > 0).sum()),
        zero=int((z == 0).sum()),
        negative=int((z < 0).sum()),
    )


def controls():
    if (
        not __debug__
        or sha(old.REPORT) != STOCK
        or sha(old.SEALED) != FROZEN
        or sha(prior.CARD) != prior.PIN
    ):
        raise ValueError("Expected frozen text benchmark")
    h = old.confirm(plan.EXAMS)
    info = read(old.SEALED)
    original = read(old.REPORT)
    spec = read(prior.CARD)
    assert info["roster"] == plan.EXAMS and info["chosen"] == original["chosen"] == "ordinary"
    assert original["freeze"] == FROZEN
    identity = spec["bindings"][spec["language"]["file"]]
    answers = {}
    codec = old.native_codec()
    for k in old.GROUPS:
        evidence = old.path("ordinary", k)[2]
        assert sha(evidence) == info["records"]["ordinary"][k]
        signed = read(evidence)
        assert signed["system"]["weights"] == identity
        actions, _ = old.recover("ordinary", k, signed, h, codec)
        answers[k] = {a["id"]: a for a in actions}
        assert len(answers[k]) == len(actions)
    return h, answers, original


def converted(out, *, threshold=False):
    a = out["answer"]
    stop = "control" if not a["valid"] and a["controls"] else a["stop"]
    return dict(
        id=out["uid"],
        valid=a["valid"],
        text=a["visible" if threshold else "raw"].strip(),
        stop="cap" if stop in ("width", "limit") else stop,
        lost=int(stop == "capacity"),
    )


def grades(p, y, wrong):
    row = old.judge(p, y, wrong)
    if "chrf" in row:
        row["ended_chrf"] = row["chrf"] * int(y["valid"] and y["stop"] == "eos")
    return row


def paired(individual):
    z = defaultdict(dict)
    for r in individual:
        if r["side"] in z[r["unit"]]:
            raise ValueError("Duplicated question")
        z[r["unit"]][r["side"]] = r
    if not all(set(a) == {0, 1} for a in z.values()):
        raise ValueError("Incomplete pair")
    return z


def aggregate(rows, arm):
    props = {k: [t["grades"][arm][k] for t in rows] for k in rows[0]["grades"][arm]}
    out = {
        k: float(np.mean(values))
        if k in ("f1", "content_f1", "chrf", "wrong", "delta", "ended_chrf")
        else int(sum(values))
        for k, values in props.items()
    }
    if rows[0]["task"] in old.MULTIPLE:
        both = paired(rows)
        props["both"] = [int(all(r["grades"][arm]["exact"] for r in a.values())) for a in both.values()]
        out.update(both=sum(props["both"]))
    return out, props


def segment(rows, task, prior_result):
    units = [r["unit"] for r in rows]
    report = {}
    values = {}
    for k in rows[0]["grades"]:
        report[k], values[k] = aggregate(rows, k)
    for k, v in prior_result.items():
        if not math.isclose(report["prior"][k], v, rel_tol=1e-11, abs_tol=1e-12):
            raise ArithmeticError((task, k, v, report["prior"][k]))
    comparisons = {}
    for name, x, y in [
        ("new_minus_prior", "writer", "prior"),
        ("separate_minus_prior", "separate", "prior"),
        ("separate_minus_single", "separate", "writer"),
    ]:
        if x not in values:
            continue
        intervals = {}
        for metric in ("exact", "f1", "ended_chrf", "chrf", "both"):
            if metric in values[x]:
                groups = list(dict.fromkeys(units)) if metric == "both" else units
                intervals[metric] = interval(groups, values[x][metric], values[y][metric])
        comparisons[name] = intervals
    return dict(n=len(rows), groups=len(set(units)), scores=report, paired=comparisons)


def recompute(ledger, former):
    by = defaultdict(lambda: defaultdict(list))
    for r in ledger:
        by[r["task"]][r["tag"]].append(r)
    output = {}
    if set(by) != set(old.GROUPS):
        raise ValueError("Missing tasks")
    for task, splits in by.items():
        report = {}
        for k, rows in splits.items():
            assert len(rows) == former["sets"][task][k]["n"]
            summary = segment(rows, task, former["sets"][task][k]["arms"]["ordinary"])
            if task in old.MULTIPLE and k.endswith("/intact"):
                other = splits[k.removesuffix("/intact") + "/exchanged"]
                assert [(r["unit"], r["side"]) for r in rows] == [(r["unit"], r["side"]) for r in other]
                summary["intact_minus_displaced"] = {
                    arm: interval(
                        [r["unit"] for r in rows],
                        [r["grades"][arm]["exact"] for r in rows],
                        [r["grades"][arm]["exact"] for r in other],
                    )
                    for arm in rows[0]["grades"]
                }
            report[k] = summary
        output[task] = report
    decision = {}
    for lang in ("en", "zh"):
        group = output["mlqa"][lang + "/intact"]
        tests = output["xquad"][lang]["scores"]
        decision[lang] = dict(
            improve=group["paired"]["new_minus_prior"]["exact"]["interval"][0] > 0,
            source=group["intact_minus_displaced"]["writer"]["interval"][0] > 0,
            corroborate=tests["writer"]["exact"] >= tests["prior"]["exact"],
        )
    return output, decision


def evaluate(reference, prior_rows, ordinary, extra):
    records = []
    for k, items in reference.items():
        for p in items:
            uid = p["id"]
            unit = p["unit"]
            tag = p["language"]
            if k in old.MULTIPLE:
                tag += "/" + p["mode"]
            if k == "translate":
                tag += "/" + p["origin"]
            # Rotate among the same language and corpus, matching the old group scorer.
            wrong = None
            if k == "translate":
                compatible = [
                    q for q in items if (q["language"], q["origin"]) == (p["language"], p["origin"])
                ]
                wrong = compatible[(compatible.index(p) + 1) % len(compatible)]["answers"][0]
            row = ordinary[uid]
            answers = dict(
                prior=prior_rows[k][uid], writer=converted(row), display=converted(row, threshold=True)
            )
            if k == "mlqa":
                answers["separate"] = converted(extra[uid])
            scores = {arm: grades(p, answer, wrong) for arm, answer in answers.items()}
            records.append(
                dict(
                    task=k,
                    unit=unit,
                    tag=tag,
                    side=p.get("slot"),
                    id=uid,
                    grades=scores,
                    bytes=row["answer"]["hash"],
                    stop=row["answer"]["stop"],
                    uncertain=row["answer"]["low"],
                )
            )
    assert len(records) == len(ordinary) == 6976 and len(extra) == 2048
    return records


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    verified, registry = reader.authenticated(pin)
    h, prior_rows, former = controls()

    def take(name):
        return {r["uid"]: r for r in reader.responses(name, verified, registry)}

    primary = take("exam")
    separate = take("questions")
    references = old.labels(h)
    ledger = evaluate(references, prior_rows, primary, separate)
    output, checks = recompute(ledger, former)
    report = dict(
        interpreter=pin,
        baseline=STOCK,
        controls=FROZEN,
        scripts={k: sha(k) for k in CODE},
        results=output,
        tests=checks,
        reading_pass=all(all(c.values()) for c in checks.values()),
        seed=SEED,
        draws=TRIALS,
        ledger=save_rows(LEDGER, ledger),
        cost=receipt(root, start),
    )
    assert not report["cost"]["swap_bytes"] and report["cost"]["seconds"] < 5400
    write(RESULT, report)
    print("Scored ordinary", sha(RESULT), checks, report["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
