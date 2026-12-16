"""Join protected reference answers to both closed studies. Release aggregates only."""

from __future__ import annotations
from collections import Counter
import os
import sys
from time import perf_counter

import numpy as np

from research.glyph_law.inputs import bounds
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from . import (
    enroll as e,
    retain,
    seal,
    credit,
    archives as a,
    projection as scan,
    inference as c,
    larger,
    align,
)

OUT = a.PUBLIC / "result.json"
SCORES = a.PRIVATE / "grades.jsonl.gz"
OLD = a.PRIVATE / "repeated.jsonl.gz"
DRAWS = 10000
CODES = ("anls", "exact", "literal")
ORACLE = "reachable"
PRIMARY = (*c.METHODS, ORACLE)
PAIRS = (("spatial", "original"), ("spatial", "erase"), ("spatial", "exchange"), ("spatial", "flat"))
CONTROL = ("fresh", "image", "question", "image_stopped", "question_stopped")
CONTROL_PAIRS = (
    ("image", "question"),
    ("fresh", "image"),
    ("fresh", "image_stopped"),
    ("image_stopped", "question_stopped"),
    ("fresh", "question"),
)


def official(pin):
    """Only this post-freeze function requests the validation answer column."""
    closed = seal.check(pin)
    questions = e.verify(closed["binding"]["roster"])
    values = []
    for path, _, h in a.entries("validation"):
        for x in scan.open_shard(path, h, [*e.ASK, "answers"]):
            row = questions[len(values)]
            if any(row[k] != v for k, v in e.profile(x).items()):
                raise ValueError("Reference address mismatch")
            answers = x["answers"]
            if (
                not isinstance(answers, list)
                or not answers
                or any(not isinstance(y, str) for y in answers)
            ):
                raise ValueError("Unexpected publisher answer format")
            values.append(tuple(answers))
    if len(values) != len(questions):
        raise ValueError("Incomplete validation bank")
    return values


def measures(text, references):
    credit0 = credit.utility(text, references)
    return dict(
        anls=float(credit0),
        exact=int(credit0 == 1),
        literal=int(bool(credit.clean(text)) and text in references),
    )


def support(page, refs):
    if not page:
        return dict(anls=0.0, exact=0, literal=0, addresses=0)
    best, sites = credit.addresses(page, refs)
    for location in sites:
        i, offset = divmod(location, credit.WIDTH)
        j = i + 1 + offset
        if not 0 <= i < j <= len(page) or j - i > 96 or credit.utility(page[i:j], refs) != best:
            raise ArithmeticError("Incorrect maximum")
    literal = any(credit.clean(t) and len(t) <= 96 and t in page for t in refs)
    return dict(anls=float(best), exact=int(best == 1), literal=int(literal), addresses=len(sites))


def score(records, references, large):
    source, _, pages, calls, fresh = records
    targets = {x["index"]: x for x in fresh}
    comparator = {(r["index"], r["view"]): r for r in large}
    count = set()
    result = []
    words = {}
    for pid, g in pages.items():
        if g["failure"]:
            words[pid] = ""
        else:
            page = c.api.p.document(align.restore(g["observations"]), g["shape"])
            words[pid] = page.support_view()
            if len(page) != g["length"]:
                raise ValueError("Wrong camera record")
    for q, r, refs in zip(source, calls, references, strict=True):
        i = q["index"]
        if (i, q["id"], q["page"]) != (r["index"], r["id"], r["source"]):
            raise ValueError("Unmatched outputs")
        scores = {k: measures(v["text"], refs) for k, v in r["outputs"].items()}
        page = words[r["source"]]
        scores[ORACLE] = support(page, refs)
        for name in ("original", "spatial", "flat", "erase"):
            if any(scores[name][k] > scores[ORACLE][k] for k in CODES):
                raise ArithmeticError("An emitted phrase exceeded the camera's exact ceiling")
        item = dict(
            index=i,
            id=q["id"],
            page=q["page"],
            document=q["document"],
            clean=q["clean"],
            timing=q["timing"],
            scores=scores,
            windows=r["outputs"]["spatial"].get("windows", 0),
            length=len(page),
            reference_count=len(refs),
            reference_lengths=[len(t) for t in refs],
            duplicate_asking=q["exposure"]["wording"],
            status=r["outputs"]["spatial"]["status"],
        )
        if q["timing"] is not None:
            z = targets[i]
            if z["timing"] != q["timing"] or z["id"] != q["id"]:
                raise ValueError("Different timing source")
            subset = {"fresh": measures(z["reply"]["text"], refs)}
            for v in larger.VIEWS:
                row = comparator[i, v]
                if row["id"] != q["id"] or row["question"] != e.tag(q["question"]):
                    raise ValueError("Wrong baseline")
                count.add((i, v))
                subset[v] = measures(row["text"], refs)
                subset[v + "_stopped"] = measures(row["text"] if row["stop"] == "eos" else "", refs)
            item["timed"] = subset
        result.append(item)
    if count != set(comparator):
        raise ValueError("Unscored comparison")
    return result


def pct(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def distribution(ids, values, reps=DRAWS):
    """One draw per source, with its actual number of questions. Seed resets for each panel."""
    groups = {doc: i for i, doc in enumerate(dict.fromkeys(ids))}
    n = len(groups)
    if not n or len(ids) != len(values):
        raise ValueError("Missing document")
    mapped = np.asarray([groups[k] for k in ids])
    unit = np.zeros((n, values.shape[1] + 1), np.float64)
    np.add.at(unit[:, :-1], mapped, values)
    unit[:, -1] = np.bincount(mapped, minlength=n)
    rng = np.random.Generator(np.random.PCG64(e.SEED))
    result = np.empty((reps, values.shape[1]), np.float64)
    for i in range(0, reps, 256):
        k = min(256, reps - i)
        draw = rng.integers(0, n, size=(k, n))
        totals = unit[draw].sum(1)
        result[i : i + k] = totals[:, :-1] / totals[:, -1:]
    return result


def panel(rows, methods=PRIMARY, pairs=PAIRS, field="scores", reps=DRAWS):
    if not rows:
        return None
    doc = [r["document"] for r in rows]
    spans = [(m, k) for m in methods for k in CODES]
    value = np.array([[r[field][m][k] for m, k in spans] for r in rows], dtype=float)
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError("Bad credits")
    draws = distribution(doc, value, reps)
    by_arm = {}
    for name in methods:
        x = [spans.index((name, k)) for k in CODES]
        scores = value[:, x]
        by_arm[name] = dict(
            counts={k: int(n) for n, k in zip(scores.sum(0)[1:], CODES[1:], strict=True)},
            zero=int((scores[:, 0] == 0).sum()),
            partial=int(((scores[:, 0] > 0) & (scores[:, 0] < 1)).sum()),
            means=dict(zip(CODES, scores.mean(0).tolist(), strict=True)),
            intervals=dict(zip(CODES, pct(draws[:, x]), strict=True)),
        )
    changes = {}
    for left, right in pairs:
        ix = [spans.index((left, k)) for k in CODES]
        jx = [spans.index((right, k)) for k in CODES]
        diff = value[:, ix] - value[:, jx]
        curves = draws[:, ix] - draws[:, jx]
        changes[left + "-" + right] = dict(
            delta=dict(zip(CODES, diff.mean(0).tolist(), strict=True)),
            wins=dict(zip(CODES, (diff > 0).sum(0).tolist(), strict=True)),
            losses=dict(zip(CODES, (diff < 0).sum(0).tolist(), strict=True)),
            intervals=dict(zip(CODES, pct(curves), strict=True)),
        )
    return dict(
        questions=len(rows),
        documents=len(set(doc)),
        pages=len({r["page"] for r in rows}),
        methods=by_arm,
        changes=changes,
    )


def decomposition(rows):
    if not rows:
        return None
    top = np.array([x["scores"][ORACLE]["anls"] for x in rows])
    selected = np.array([x["scores"]["spatial"]["anls"] for x in rows])
    extractable = top == 1
    if (selected > top).any():
        raise ArithmeticError("Negative selection loss")
    return dict(
        n=len(rows),
        mean_credit=float(selected.mean()),
        unavailable_credit=float((1 - top).mean()),
        lost_selection=float((top - selected).mean()),
        no_support=int((top == 0).sum()),
        normalized_reachable=int(extractable.sum()),
        normalized_correct=int((selected == 1).sum()),
        missed_reachable=int((extractable & (selected < 1)).sum()),
        average_reachable=float(selected[extractable].mean()) if extractable.any() else None,
    )


def price(compare):
    budget = read(c.CLOCK)
    other = read(larger.OUT)

    def board(cost, i):
        x, y = cost["energy"][i : i + 2]
        if not all(len(p.get("boards", [])) == 1 for p in (x, y)):
            return dict(id=None, joules=None)
        one, two = x["boards"][0], y["boards"][0]
        if one["uuid"] != two["uuid"]:
            raise ValueError("Board changed")
        return dict(id=one["uuid"], joules=(two["millijoules"] - one["millijoules"]) / 1000.0)

    joules = dict(fresh=board(budget, 1), image=board(other, 0))
    matched = bool(joules["fresh"]["id"] and joules["image"]["id"] == joules["fresh"]["id"])
    counts = {k: compare["methods"][k]["counts"]["exact"] for k in ("fresh", "image")}
    times = dict(
        fresh=budget["fresh"]["total_seconds"], image=other["summary"]["image"]["total_seconds"]
    )
    weights = dict(fresh=budget["inventory"]["parameters"], image=other["parameters"]["learned"])
    if compare["questions"] != e.PANELS or min(times.values()) <= 0:
        raise ValueError("Missing timing")
    each = {k: times[k] / n if n else None for k, n in counts.items()}
    return dict(
        same_board=matched,
        whole_board=joules,
        seconds=times,
        speed_ratio=times["image"] / times["fresh"] if matched else None,
        exact=counts,
        seconds_per_exact=each,
        right_ratio=each["image"] / each["fresh"] if matched and all(each.values()) else None,
        parameters=weights,
        parameter_ratio=weights["image"] / weights["fresh"],
        peak_bytes=dict(fresh=budget["cost"]["allocated"], image=other["cost"]["allocated"]),
        load_seconds=dict(fresh=budget["load"], image=other["load"]),
        latency=dict(fresh=budget["fresh"], image=other["summary"]["image"]),
        unchanged=budget["counts"]["answer"] == e.PANELS,
    )


def decision(all_rows, clean, timed, budget, old):
    def low(panel, name, k="anls"):
        return panel["changes"][name]["intervals"][k][0] if panel else -1

    effects = {
        name: all(low(r, name) > 0 for r in (all_rows, clean))
        for name in ["spatial-" + k for k in ("original", "erase", "exchange", "flat")]
    }
    progress = all(effects[k] for k in ("spatial-original", "spatial-erase", "spatial-exchange"))
    half = all_rows["methods"]["spatial"]["means"]["exact"] >= 0.5
    superior = low(timed, "image-question") > 0
    quality = all(
        low(timed, "fresh-image", k) >= -0.03 - 1e-12
        and low(timed, "fresh-image_stopped", k) >= -0.03 - 1e-12
        for k in ("anls", "exact")
    )
    useful = progress and half and old["no_drop"]
    matched = useful and superior and quality
    return dict(
        contrasts=effects,
        improvement=progress,
        coordinate_gain=effects["spatial-flat"],
        exact_half=half,
        retained=old["no_drop"],
        useful=useful,
        comparator=superior,
        noninferiority=quality,
        at_quality=matched,
        hundredfold_parameters=matched and budget["parameter_ratio"] >= 100.0,
        hundredfold_speed=matched and budget["same_board"] and budget["speed_ratio"] >= 100.0,
    )


def run(pin):
    start = perf_counter()
    cg = bounds(10, False)
    os.umask(0o077)
    if any(x.exists() for x in (OUT, SCORES, OLD)):
        raise FileExistsError("Keep every response")
    receipt = seal.check(pin)
    b = receipt["binding"]
    records = seal.products(b)
    outputs = larger.verify(b["pins"][2], b["requests"])
    refs = official(pin)
    rows = score(records, refs, outputs)
    print("scored", len(rows), flush=True)
    earlier, repeated = retain.score(b["pins"][3])
    assert len(rows) == e.N and len(earlier) == 256
    all_rows = panel(rows)
    clean = panel([x for x in rows if x["clean"]])
    timed = panel(
        sorted((x for x in rows if "timed" in x), key=lambda x: x["timing"]),
        CONTROL,
        CONTROL_PAIRS,
        "timed",
    )
    cost = price(timed)
    action = decision(all_rows, clean, timed, cost, repeated)
    gaps = dict(
        all=decomposition(rows),
        disjoint=decomposition([x for x in rows if x["clean"]]),
        one_window=decomposition([x for x in rows if x["windows"] == 1]),
        multiple=decomposition([x for x in rows if x["windows"] >= 2]),
        wording_seen=decomposition([x for x in rows if x["duplicate_asking"]]),
    )
    sha_main = save_rows(SCORES, rows)
    sha_prior = save_rows(OLD, earlier)
    if list(load_rows(SCORES, sha_main)) != rows or list(load_rows(OLD, sha_prior)) != earlier:
        raise ValueError("Readback mismatch")
    bind = dict(
        freeze=pin,
        code=sha(__file__),
        addresses=sha(credit.SOURCE),
        span=sha(credit.__file__),
        retention=sha(retain.__file__),
    )
    result = dict(
        binding=bind,
        seed=e.SEED,
        draws=DRAWS,
        all=all_rows,
        disjoint=clean,
        coverage=gaps,
        controls=timed,
        earlier=repeated,
        cost=cost,
        decision=action,
        cases=sha_main,
        printed=sha_prior,
        statuses=dict(Counter(x["status"] for x in rows)),
        complete=True,
        resources=e.cost(cg, start),
    )
    if sha(seal.OUT) != pin:
        raise ValueError("Released answers changed")
    write(OUT, result)
    print("terminal", sha(OUT), action, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
