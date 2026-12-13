"""Measure complete source rectangles. Aggregate after the last held prediction."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import sys
import time

import fitz
import numpy as np

from radial.stream_entry_pixels import FORMS
from research import train_stream_extent as fit
from research import emit_stream_extent as emit
from research import grade_stream_entries as old
from research.emit_stream_inline import cpu, receipt
from research.stream_entry_inventory import BOOKS, original, source, fingerprint
from research.stream_legend import sha, read, write

RESULT = fit.OUT / "result.json"
SEED = 942012
CONTRASTS = (
    ("conditional", "locator"),
    ("conditional-low", "locator-low"),
    ("conditional-low", "conditional"),
    ("locator-low", "locator"),
    ("conditional", "conditional/pixels"),
    ("locator", "locator/pixels"),
)


def authenticate(part, seal):
    path = emit.frozen(part)
    if not __debug__ or sha(path) != seal:
        raise ValueError("Unrecognized prediction receipt")
    frozen = read(path)
    assert frozen["part"] == part and frozen["code"] == emit.code()
    assert frozen["registration"] == sha(fit.REG)
    if part == "test":
        schedule, models, thresholds = emit.load_calibration(frozen["calibration"])
        assert schedule == frozen["schedule"] and models == frozen["fits"]
    else:
        thresholds = None
    reg = emit.verified(frozen["schedule"], frozen["fits"])
    assert len(frozen["folds"]) == len(fit.SPLITS)
    assert set(frozen["files"]) == {"pages.zip"} | {f"{i}.json" for i in fit.SPLITS}
    assert all(sha(emit.outputs(part) / name) == digest for name, digest in frozen["files"].items())
    for k in fit.SPLITS:
        emit.inputs(part, k, reg)
    return frozen, reg, thresholds


def measurements(target, output, im):
    ink = old.integral(np.asarray(im) < 160)
    items = output["regions"]
    refs = []
    for row, item in enumerate(target["rows"]):
        answer = tuple(int(x * s) for x, s in zip(item["right"], im.size * 2, strict=True))
        values = old.quality(target, row, items, im)
        for val, cand in zip(values, items, strict=True):
            pred = cand["box"]
            n = old.amount(ink, old.intersect(answer, pred))
            val.update(
                ink_recall=n / max(1, old.amount(ink, answer)),
                ink_precision=n / max(1, old.amount(ink, pred)),
            )
        refs.append(values)
    return refs


def observe(k, part, reg, cutoffs):
    places = fit.path(k)
    record = reg["each"][k]["parts"][part]
    assert sha(places / part / "key.json") == record["files"]["key.json"]
    assert sha(places / (part + ".json")) == record["records"]
    keys = read(places / part / "key.json")
    headers, _ = emit.inputs(part, k, reg)
    predictions = read(emit.outputs(part) / f"{k}.json")
    truth = read(places / (part + ".json"))
    rows = []
    with ExitStack() as pool:
        docs = {b: pool.enter_context(fitz.open(source(b))) for b in BOOKS}
        for pn, (target, page, out) in enumerate(zip(truth, headers, predictions, strict=True)):
            assert page["pixels"] == target["pixels"] == out["pixels"] and page["ids"] == out["ids"]
            assert set(out["arms"]) == set(emit.KEYS)
            im = original(docs[target["book"]][target["page"] - 1])
            assert fingerprint(im) == out["pixels"] and list(im.size) == out["size"]
            choices = measurements(target, out, im)
            for ix, uid in enumerate(out["ids"]):
                req = keys.pop(uid)
                assert req["page"] == pn
                j = req["row"]
                real = req["case"] == "present"
                ans = target["rows"][j]["right"]
                short = (ans[3] - ans[1]) < fit.SHORT
                row = dict(
                    id=uid,
                    fold=k,
                    page=pn,
                    book=page["book"],
                    pixels=out["pixels"],
                    form=req["method"],
                    row=j,
                    real=real,
                    short=short,
                    options={},
                )
                for name, arm in out["arms"].items():
                    pool_ids = arm["options"]
                    winner = arm["best"][ix]
                    scores = arm["scores"][ix]
                    assert len(scores) == len(pool_ids)
                    if winner is None:
                        assert not scores
                        value = -2.0
                    else:
                        value = scores[winner]
                        assert np.isfinite(value) and value == max(scores) and -1.01 <= value <= 1.01
                    opts = [choices[j][z] for z in pool_ids] if real else []
                    picked = opts[winner] if real and winner is not None else {}
                    record_case = dict(
                        score=value,
                        choice=winner,
                        quality=picked,
                        reachable=int(any(o["strict"] for o in opts)),
                    )
                    if cutoffs is not None:
                        returned = arm["choices"][ix]
                        assert returned == (winner if value >= cutoffs[name] else None)
                        record_case.update(
                            accepted=returned is not None,
                            hit=int(returned is not None and picked.get("strict", 0)),
                        )
                    row["options"][name] = record_case
                rows.append(row)
    assert not keys and len(rows) == record["requests"]
    return rows


def totals(rows, thresholds):
    if not rows:
        return {}
    out = {}
    for name in emit.KEYS:
        records = []
        for r in rows:
            v = r["options"][name]
            threshold = thresholds[r["fold"]][name]
            pick = v["choice"] is not None and v["score"] >= threshold
            option = {**v, "score": 1.0 if pick else -1.0}
            records.append(dict(real=r["real"], reachable=v["reachable"], options={name: option}))
        out[name] = old.measure(records, name, 0.0)
    return out


def summarize(rows, thresholds):
    groups = {"all": rows}
    for book in BOOKS:
        subset = [r for r in rows if r["book"] == book]
        groups[book] = subset
        for form in FORMS:
            groups[book + "/" + form] = [r for r in subset if r["form"] == form]
        for flag, title in ((True, "short"), (False, "long")):
            groups[book + "/" + title] = [r for r in subset if r["short"] == flag]
    return {k: totals(v, thresholds) for k, v in groups.items()}


def contrast(left, right):
    return left + " vs " + right


def paired(rows):
    positives = [r for r in rows if r["real"]]
    units = defaultdict(list)
    for r in positives:
        scores = [r["options"][arm]["hit"] for arm in emit.KEYS]
        units[r["book"], r["fold"], r["page"]].append([1, *scores])
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = {book: np.zeros((10000, 1 + len(emit.KEYS)), dtype=np.int64) for book in BOOKS}
    for book in BOOKS:
        for k in fit.SPLITS:
            table = np.array(
                [np.sum(units[key], axis=0) for key in sorted(units) if key[:2] == (book, k)]
            )
            n = len(table)
            if n == 0:
                raise ValueError("Empty fold")
            draw = rng.integers(0, n, size=(10000, n))
            samples[book] += table[draw].sum(axis=1)
    samples["all"] = sum(samples.values())
    answer = {}
    for book, table in samples.items():
        group = {}
        members = [r for r in positives if book == "all" or r["book"] == book]
        for left, right in CONTRASTS:
            dif = np.array([r["options"][left]["hit"] - r["options"][right]["hit"] for r in members])
            x = 1 + emit.KEYS.index(left)
            y = 1 + emit.KEYS.index(right)
            delta = (table[:, x] - table[:, y]) / table[:, 0]
            group[contrast(left, right)] = dict(
                n=len(dif),
                gains=int(sum(dif > 0)),
                losses=int(sum(dif < 0)),
                difference=float(dif.mean()),
                interval=np.quantile(delta, [0.025, 0.975]).tolist(),
            )
        answer[book] = group
    return answer


def qualifications(summary, pairs):
    def rate(group, arm="conditional"):
        return summary[group][arm]["strict_rate"]

    def lower(group, x="conditional", y="locator"):
        return pairs[group][contrast(x, y)]["interval"][0]

    gates = {}
    for book in BOOKS:
        gates[book + "/type"] = rate(book + "/type") >= 0.7
        gates[book + "/photo"] = rate(book + "/photo") >= 0.55
        gates[book + "/stream"] = rate(book + "/stream") >= 0.55
        gates[book + "/absence"] = summary[book]["conditional"]["false_rate"] <= 0.10
    gates["gain-root"] = lower("jin-root") > 0
    gates["retention-affix"] = lower("jin-affix") > -0.03
    gates["gain-pool"] = lower("all") > 0
    gates["gain-match"] = lower("all", "conditional", "conditional/pixels") > 0
    return gates


def review(part, pin):
    start = time.perf_counter()
    cg = cpu()
    if part not in ("dev", "test"):
        raise ValueError(part)
    destination = emit.CAL if part == "dev" else RESULT
    if destination.exists():
        raise FileExistsError(destination)
    frozen, reg, cutoffs = authenticate(part, pin)
    report = dict(
        code=emit.code(), schedule=frozen["schedule"], fits=frozen["fits"], registration=sha(fit.REG)
    )
    rows = []
    for k in fit.SPLITS:
        block = observe(k, part, reg, None if cutoffs is None else cutoffs[k])
        print(k, part, len(block), flush=True)
        rows.extend(block)
    if part == "dev":
        cutoffs = []
        for k in fit.SPLITS:
            cohort = [r for r in rows if r["fold"] == k]
            cutoffs.append({name: old.threshold(cohort, name) for name in emit.KEYS})
        report.update(dev=pin, cutoffs=cutoffs)
    else:
        assert len(set(r["pixels"] for r in rows)) == reg["assessment_pages"]
        report.update(test=pin, calibration=frozen["calibration"], seed=SEED, draws=10000)
    report.update(
        summary=summarize(rows, cutoffs), pages=len(set(r["pixels"] for r in rows)), requests=len(rows)
    )
    if part == "test":
        report["comparisons"] = paired(rows)
        report["rules"] = qualifications(report["summary"], report["comparisons"])
        report["eligible"] = all(report["rules"].values())
    else:
        assert all(
            totals([r for r in rows if r["fold"] == k], cutoffs)[name]["false_rate"] <= 0.05
            for k in fit.SPLITS
            for name in emit.KEYS
        )
    report["cost"] = receipt(cg, start)
    write(destination, report)
    print(sha(destination), report.get("rules"), report["cost"], flush=True)


def authorize(schedule, pin):
    if not __debug__ or sha(RESULT) != pin:
        raise ValueError("No full-sample authorization")
    verdict = read(RESULT)
    assert verdict["schedule"] == schedule and verdict["code"] == emit.code() and verdict["eligible"]
    assert verdict["rules"] == qualifications(verdict["summary"], verdict["comparisons"]) and all(
        verdict["rules"].values()
    )
    assert sha(emit.frozen("test")) == verdict["test"] and sha(emit.CAL) == verdict["calibration"]
    assert sha(fit.OUT / "recount.json") == read(fit.OUT / "release.json")["recount"]
    assert read(fit.OUT / "release.json")["result"] == pin and read(fit.OUT / "recount.json")["verified"]


if __name__ == "__main__":
    review(*sys.argv[1:])
