"""Independently recover the source rectangles, spellings and full-view costs."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research.emit_stream_inline import cpu, receipt
from research.reading_transfer import grade as continuation
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.visual_language import parity
from research.visual_reading import replay, grade as earlier, reserve as r
from research.visual_uncertainty import grade as means
from . import emit as e

OUT = e.PUBLIC / "result.json"
LOG = e.PRIVATE / "grades.gz"
CODE = tuple(
    sorted(
        set(
            (
                *continuation.CODE,
                *e.CODE,
                "research/alphabet_attention/grade.py",
                "research/visual_uncertainty/grade.py",
            )
        )
    )
)


def paired(records, get):
    """Compare actual crops and region coordinates, not just their correctness."""
    n = len(records) // 2
    counts = Counter()
    for a, b in zip(records[:n], records[n:], strict=True):
        assert (a["camera"], b["camera"]) == e.NAMES
        assert all(a[k] == b[k] for k in ("id", "slot", "condition", "format", "question", "raster"))
        x, y = a["reply"], b["reply"]
        counts["calls"] += 1
        if x["error"] and x["error"] == y["error"]:
            counts["common_failures"] += 1
        if not a["slot"] and a["condition"] == "aligned":
            counts["views"] += 1
            if not x.get("scan") or not y.get("scan"):
                counts["both_missing"] += int(not x.get("scan") and not y.get("scan"))
            else:
                old, new = [json.loads(get("crops", t["scan"])) for t in (x, y)]
                same = old["boxes"] == new["boxes"]
                counts["same_cuts"] += int(same)
                counts["same_field"] += int(same and old["choices"] == new["choices"])
        if x["error"] or y["error"]:
            continue
        counts["returned_both"] += 1
        first, second = [
            json.loads(get("crops", t["scan"]))["boxes"][t["left"] : t["right"]] for t in (x, y)
        ]
        counts["region"] += int(first == second)
        for k in ("visible", "observed", "spelling"):
            counts[k] += int(
                x[k] == y[k] and (k != "spelling" or (x["holes"] == y["holes"] and x[k] is not None))
            )
        counts["same_reply"] += int(
            first == second and all(x[k] == y[k] for k in ("visible", "observed", "spelling", "holes"))
        )
    return counts


def reconstruct(seal, runs_grade, transfer_grade):
    proof = e.closed(seal)
    binding = proof["bindings"]
    pin, g = binding["assembly"]["inputs"][3:5]
    if sha(means.OUT) != runs_grade or sha(continuation.OUT) != transfer_grade:
        raise ValueError("Require both independent score receipts")
    a, b = read(continuation.OUT), read(means.OUT)
    assert [a["answers"], b["answers"]] == binding["inputs"] and b["history"] == g
    assert b["code"] == sha(means.__file__) and a["code"] == {k: sha(k) for k in continuation.CODE}
    past = e.base.closed(e.transfer.PRIOR, pin)
    old = parity.before(g, pin)
    gen, meta = replay.comparisons(e.STUDY, past, old["control"])
    press, docs, photos = e.base.enrollment(e.STUDY)
    fresh = replay.native_rows(e.STUDY, proof, docs, photos)
    assert proof["register"] == replay.hash_cells(replay.stamps())
    flags = replay.exposure.verify(past["bindings"]["inputs"][2])
    p = load_rows(continuation.LEDGER, a["ledger"])
    m = load_rows(means.LOG, b["ledger"])
    assert sha(r.Y) == read(r.OUT)["targets"]
    answers = read(r.Y)
    counts = Counter()
    rows = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(e.STUDY.archive / (k + ".zip")))
            for k in ("pages", "answers", "crops")
        }
        used = {k: set() for k in archives}

        def get(kind, key):
            used[kind].add(key)
            return replay.verify.verified_bytes(archives[kind], key)

        for doc, img, ref, parent, prior in zip(docs, photos, answers, p, m, strict=True):
            i = doc["id"]
            assert prior["id"] == parent["id"] == i and prior["key"] == parent["key"] == doc["key"]
            assert prior["overlap"] == parent["overlap"] == flags[i]
            calls = fresh[i]
            counts.update(paired(calls, get))
            now = replay.assess(e.STUDY, doc, press, calls, ref, img, gen[i], get)
            q = now["scores"]
            for k, part in prior["scores"].items():
                if k.startswith("qwen-"):
                    assert q[k] == part == parent["systems"]["original"][k]
                elif k.startswith(("runs-", "joint-", "local-")):
                    q[k] = part
            for k, part in parent["systems"]["interaction"].items():
                if k.startswith("joint-"):
                    q["interaction-" + k[6:]] = part
            now["overlap"] = flags[i]
            rows.append(now)
            if len(rows) % 64 == 0:
                print("reconstructed", len(rows), flush=True)
        assert all(used[k] == set(t.namelist()) for k, t in archives.items())
    assert counts["views"] == 1024 and counts["calls"] == 4096 and len(rows) == 512
    return rows, dict(counts), proof, meta


def pairs():
    for v in r.VIEWS:
        ref = "qwen-" + v
        yield ref, "qwen-question"
        for name in e.NAMES:
            here = name + "-" + v
            yield here, here + "-erased"
            for suffix in ("", "-spelling", "-joint-hit"):
                yield here + suffix, ref
                if name == "streamed":
                    for old in ("dense", "interaction", "runs"):
                        yield here + suffix, old + "-" + v + suffix
    for name in (*e.NAMES, "interaction", "runs", "qwen"):
        yield name + "-clean", name + "-jpeg"


def summarize(rows, repeats=earlier.REPEATS):
    parts = {}
    averages = {}
    draws = {}
    for j, key in enumerate(r.NAMES):
        subset = [x for x in rows if x["key"] == key]
        n = len(subset)
        assert n
        values, counts = earlier.binary(subset)
        indices = earlier.reference.draws(n, earlier.SEED["new"] + j, repeats)
        weights = np.stack([np.bincount(s, minlength=n) for s in indices]) / float(n)
        names = list(values)
        x = np.stack([values[k] for k in names], 2).astype("f8")
        hits = weights @ x.mean(1)
        both = weights @ x.prod(1)
        dist = {}
        for tag, h, b in zip(names, hits.T, both.T, strict=True):
            counts[tag].update(interval=earlier.interval(h), both_interval=earlier.interval(b))
            averages.setdefault(tag, []).append((counts[tag]["rate"], counts[tag]["both"] / n))
            draws.setdefault(tag, []).append((h, b))
            dist[tag] = h
        tests = {}
        for a, b in pairs():
            d = values[a] - values[b]
            tests[a + "/" + b] = dict(
                delta=float(d.mean()),
                interval=earlier.interval(dist[a] - dist[b]),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
        parts[key] = dict(n=n, scores=counts, comparisons=tests)
    assert sum(s["n"] for s in parts.values()) == len(rows)
    macro = {}
    overall = {t: np.mean(d, axis=0) for t, d in draws.items()}
    for k, v in overall.items():
        rate, both = np.mean(averages[k], axis=0)
        macro[k] = dict(
            rate=float(rate),
            both=float(both),
            interval=earlier.interval(v[0]),
            both_interval=earlier.interval(v[1]),
        )
    paired = {
        a + "/" + b: dict(
            delta=macro[a]["rate"] - macro[b]["rate"],
            interval=earlier.interval(overall[a][0] - overall[b][0]),
        )
        for a, b in pairs()
    }
    return dict(collections=parts, macro=macro, comparisons=paired)


def clocks(rows):
    result = earlier.timing(rows)
    for name in (*e.NAMES, "interaction", "runs"):
        data = []
        for row in rows:
            scores = dict(row["scores"])
            for v in r.VIEWS:
                scores["joint-" + v] = scores[name + "-" + v]
            data.append(dict(scores=scores))
        for k, cost in earlier.timing(data).items():
            if k.startswith("joint-"):
                result[name + k[5:]] = cost
            else:
                assert result[k] == cost
    for doc in result.values():
        doc["seconds_per_hit"] = sum(doc["full"]["seconds"]) / doc["exact"] if doc["exact"] else None
    return result


def decide(stats, timing, native, generator, agreement):
    device = earlier.devices(native, generator)
    parameters = generator["parameters"]["learned"]
    trained = native["models"]["streamed"]["inventory"]["total"]
    assert parameters == 2_127_532_032 and trained == 21_156_826
    groups = stats["collections"]

    def lower(k):
        return stats["comparisons"][k]["interval"][0]

    def margin(k):
        return min(d["comparisons"][k]["delta"] for d in groups.values())

    def floor(k):
        return min(d["comparisons"][k]["interval"][0] for d in groups.values())

    def speed(k):
        return timing[k]["full"]["median_seconds"]

    gates = {}
    views = {}
    for v in r.VIEWS:
        tag = "streamed-" + v
        full = "dense-" + v
        large = "qwen-" + v
        direct = tag + "/" + full
        changed = lower(tag + "/" + tag + "-erased") > 0
        clock = timing[tag]
        caps = dict()
        for k in ("interaction", "runs"):
            label = tag + "/" + k + "-" + v
            caps[k] = lower(label) > -0.03 and margin(label) >= -0.03
        gates[v] = dict(
            faster_than_dense=speed(tag) < speed(full),
            reads_question=changed,
            repeatable=clock["unchanged"] == clock["calls"],
            retains_dense=lower(direct) > -0.01,
            **caps,
        )
        views[v] = dict(
            dense_over_stream=speed(full) / speed(tag),
            image_gain=lower(large + "/qwen-question") > 0,
            physical_floor=floor(tag + "/" + large),
            spelling_floor=floor(tag + "-spelling/" + large),
            combined_floor=floor(tag + "-joint-hit/" + large),
            full_ratio=speed(large) / speed(tag),
            physical_ratio=speed(large) / clock["physical"]["median_seconds"],
            stable=all(timing[k]["unchanged"] == timing[k]["calls"] for k in (tag, large)),
        )
    cuts = agreement.get("same_cuts", 0) + agreement.get("both_missing", 0) == agreement["views"]
    quality = all(c["image_gain"] and c["physical_floor"] >= -0.03 for c in views.values())
    plus = all(c["image_gain"] and c["combined_floor"] >= -0.03 for c in views.values())
    faster = bool(device) and all(c["full_ratio"] >= 100 and c["stable"] for c in views.values())
    return dict(
        deploy=cuts and all(all(t.values()) for t in gates.values()),
        same_cuts=cuts,
        requirements=gates,
        views=views,
        total=trained,
        device=device,
        weight_ratio=parameters / trained,
        competent_and_matched=quality,
        combined=plus,
        matched_100x_weights=quality and parameters >= 100 * trained,
        matched_100x_latency=quality and faster,
        matched_100x_with_spelling=plus and faster,
    )


def main(seal, runs_grade, transfer_grade):
    start = perf_counter()
    root = cpu()
    if LOG.exists() or OUT.exists():
        raise FileExistsError("Keep the first grades")
    code = {k: sha(k) for k in CODE}
    rows, agreement, native, generator = reconstruct(seal, runs_grade, transfer_grade)
    full = summarize(rows)
    approved = [x for x in rows if not x["overlap"]]
    assert len(approved) == 508
    subset = summarize(approved)
    times = clocks(rows)
    prior = read(means.OUT)
    earlier_transfer = read(continuation.OUT)
    for k, record in full["macro"].items():
        if k in prior["all"]["macro"]:
            for f, val in record.items():
                np.testing.assert_allclose(val, prior["all"]["macro"][k][f], atol=2e-13, rtol=0)
    for k, t in times.items():
        if k in prior["timing"]:
            assert {v: t[v] for v in t if v != "seconds_per_hit"} == prior["timing"][k]
        if k.startswith("interaction-"):
            assert {v: t[v] for v in t if v != "seconds_per_hit"} == earlier_transfer["timing"][
                "interaction"
            ][k.replace("interaction-", "joint-")]
    decision = decide(full, times, native, generator, agreement)
    assert code == {k: sha(k) for k in CODE}
    h = save_rows(LOG, rows)
    assert rows == list(load_rows(LOG, h))
    cost = receipt(root, start)
    assert cost["seconds"] < 1800 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            answers=seal,
            runs=runs_grade,
            transfer=transfer_grade,
            code=code,
            ledger=h,
            primary=full,
            without_pretraining_matches=subset,
            decision=decision,
            agreement=agreement,
            timing=times,
            seed=earlier.SEED["new"],
            draws=earlier.REPEATS,
            cost=cost,
        ),
    )
    print("graded", decision["deploy"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
