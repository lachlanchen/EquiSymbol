"""Evaluate complete, autonomously written responses after the joint output seal."""

from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from research.visual_dialogue import common as c
from research.ink_prediction import assess as scenes
from . import study as s, prepare, seal

DRAWS = 10000
KEY = "result"
LEDGER = s.W / "grades.jsonl.gz"
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?%?")


def number(x):
    if len(x) > 512 or not NUMBER.fullmatch(x):
        return None
    try:
        d = Decimal(x.removesuffix("%"))
        if not d.is_finite() or abs(d.as_tuple().exponent) > 2048:
            return None
        return Fraction(d) / (100 if x.endswith("%") else 1)
    except (InvalidOperation, ValueError, OverflowError):
        return None


def close(p, r):
    if p == r:
        return True
    left, right = number(p), number(r)
    if left is None or right is None:
        return False
    return 20 * abs(left - right) <= abs(right)


def chart(answers, r):
    text = (r["text"] or "").strip().casefold()
    refs = tuple(a.strip().casefold() for a in answers)
    assert refs and all(refs)
    usable = r["stop"] in c.STOP and bool(text)
    exact = text in refs
    relaxed = any(close(text, ref) for ref in refs)
    return dict(
        exact=exact,
        closed_exact=exact and usable,
        relaxed=relaxed,
        primary=relaxed and usable,
        usable=usable,
        number=number(text) is not None,
    )


def answers(roster):
    # Access only the committed human validation row offsets and retained TextVQA addresses.
    wanted = {(x["shard"], x["row"]): x for x in roster["chart"]}
    for shard in s.shards("val"):
        offset = 0
        for b in pq.ParquetFile(shard).iter_batches(
            batch_size=64,
            columns=["query", "label", "human_or_machine"],
            use_threads=False,
        ):
            for j, entry in enumerate(b.to_pylist(), offset):
                if entry["human_or_machine"] != 0:
                    continue
                hit = wanted.pop((shard.name, j))
                assert hit["question"] == entry["query"]
                yield "chart", hit["index"], entry["label"]
            offset += len(b)
    assert not wanted
    needed = {x["row"]: x for x in roster["scene"]}
    for j, raw in enumerate(scenes.references()):
        if j in needed:
            hit = needed.pop(j)
            assert (
                hit["question"] == raw["question"] and hit["id"] == raw["question_id"]
            )
            yield "scene", hit["index"], raw["answers"]
        if not needed:
            break
    assert not needed


def name(arm, view):
    return arm + "." + view


def released(pin):
    checks = s.read("sealed", pin)
    if checks["verified"]["calls"] != s.ALL:
        raise ValueError("Incomplete joint evaluation")
    pred = {}
    for row in seal.joined(checks["emissions"], pixels=False):
        k = row["task"], row["index"], name(row["arm"], row["view"])
        assert k not in pred
        pred[k] = row
    release = s.read("emit", checks["emissions"])
    assert len(pred) == s.ALL
    _, roster = prepare.read(release["state"]["source"])
    return pred, roster


def details(pin):
    pred, roster = released(pin)
    evaluator = scenes.evaluator()
    for task, index, truth in answers(roster):
        x = roster[task][index]
        values = {}
        for t, a, v in s.jobs():
            if t != task:
                continue
            tag = name(a, v)
            rec = pred.pop((task, index, tag))
            r = rec["record"]
            if task == "chart":
                credit = chart(truth, r)
            else:
                value = scenes.value(evaluator, truth, r)
                credit = dict(
                    primary=value["primary"],
                    usable=value["usable"],
                    mmf=value["mmf"],
                    matched=value["matched"],
                )
            values[tag] = dict(
                **credit,
                packet=rec["packet"],
                stop=r["stop"],
                feedback=len(r["feedback"]),
                time=rec["elapsed"],
            )
        yield dict(
            task=task,
            index=index,
            family=x["rgb"],
            clean=x.get("clean", True),
            values=values,
        )
    if pred:
        raise ValueError("Unmatched responses")


def bootstrap(x, pages):
    # Sample as many original pictures as appeared, keep all questions in each.
    # Use the same draw for every condition. The denominator varies by draw.
    _, index = np.unique(pages, return_inverse=True)
    n = 1 + int(index.max())
    size = np.bincount(index)
    grouped = np.zeros((n, x.shape[1]))
    np.add.at(grouped, index, x)
    estimates = []
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    for i in range(0, DRAWS, 64):
        rows = rng.integers(n, size=(min(64, DRAWS - i), n))
        estimates.append(grouped[rows].sum(1) / size[rows].sum(1)[:, None])
    return np.concatenate(estimates)


def interval(point, raw):
    low, high = np.quantile(raw, [0.025, 0.975])
    return dict(mean=float(point), lower=float(low), upper=float(high))


def summarize(rows):
    if not rows:
        return None
    task = rows[0]["task"]
    fields = (
        ["closed_exact", "exact", "relaxed", "number"] if task == "chart" else ["mmf"]
    )
    tags = sorted(rows[0]["values"])
    x = np.array(
        [[r["values"][k]["primary"] for k in tags] for r in rows], dtype="float64"
    )
    pages = [x["family"] for x in rows]
    draws = bootstrap(x, pages)
    result = {}
    duplicate = {}
    margins = {}
    for j, tag in enumerate(tags):
        old = x[:, j]
        details = [x["values"][tag] for x in rows]
        result[tag] = dict(
            **interval(old.mean(), draws[:, j]),
            total=float(old.sum()),
            totals={
                k: sum(r[k] for r in details)
                for k in fields + ["usable", "feedback", "time"]
            },
            stop=Counter(r["stop"] for r in details),
        )
        for i, other in enumerate(tags):
            if i == j:
                continue
            suffix = tag + " minus " + other
            diff = x[:, j] - x[:, i]
            re = draws[:, j] - draws[:, i]
            margins[suffix] = dict(
                **interval(diff.mean(), re),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                ties=int((diff == 0).sum()),
            )
            if i < j:
                duplicate[suffix] = sum(
                    q["values"][tag]["packet"] == q["values"][other]["packet"]
                    for q in rows
                )
    return dict(
        n=len(x),
        families=len(set(pages)),
        scores=result,
        contrasts=margins,
        same_packets=duplicate,
    )


def decision(chart, photo, arm="continued"):
    tests = []
    comparisons = [
        ("chart", chart, "photograph", "original", "photograph", 0),
        ("chart", chart, "photograph", "ink", "photograph", 0),
        ("chart", chart, "photograph", arm, "exchanged", 0),
        ("chart", chart, "typed", "ink", "typed", -0.02),
        ("scene", photo, "photograph", "ink", "photograph", -0.02),
        ("scene", photo, "typed", "ink", "typed", -0.02),
    ]
    if arm == "power":
        comparisons.extend(
            [
                ("chart", chart, "photograph", "continued", "photograph", 0),
                ("chart", chart, "typed", "continued", "typed", -0.02),
                ("scene", photo, "photograph", "continued", "photograph", -0.02),
                ("scene", photo, "typed", "continued", "typed", -0.02),
            ]
        )
    elif arm != "continued":
        raise ValueError("Not a continued model")
    for label, table, view, b, v, margin in comparisons:
        key = name(arm, view) + " minus " + name(b, v)
        pair = table["contrasts"][key]
        tests.append(
            dict(
                task=label,
                comparison=key,
                margin=margin,
                lower=pair["lower"],
                passed=pair["lower"] > margin
                if margin == 0
                else pair["lower"] >= margin,
            )
        )
    return dict(
        tests=tests,
        chart=all(r["passed"] for r in tests[:3]),
        general=all(r["passed"] for r in tests),
    )


def main(sealed):
    t = s.enter(KEY)
    bound = s.bind(
        s.R / "assess.py",
        s.R / "seal.py",
        s.path("sealed"),
        s.R / "prepare.py",
        scenes.s.R / "assess.py",
        scenes.edition.META,
    )
    data = list(details(sealed))
    ch = [x for x in data if x["task"] == "chart"]
    photo = [x for x in data if x["task"] == "scene"]
    assert len(ch) == s.VAL and len(photo) == s.RECHECK
    output = {
        "all": summarize(ch),
        "restricted": summarize([x for x in ch if x["clean"]]),
        "scene": summarize(photo),
    }
    sig = c.rows(LEDGER, data)
    s.publish(
        KEY,
        t,
        bound,
        seal=sealed,
        ledger=sig,
        draws=DRAWS,
        seed=s.SEED,
        results=output,
        decisions=decision(output["all"], output["scene"]),
        power=decision(output["all"], output["scene"], arm="power"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
