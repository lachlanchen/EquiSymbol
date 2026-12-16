"""Rebuild the printed observations, then score whole unseen documents."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import product
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from research.visual_language import parity
from research.visual_reading import replay, grade as earlier, reserve as r
from . import emit as e

OUT = e.PUBLIC / "result.json"
LOG = e.PRIVATE / "grades.gz"


def rebuild(seal, history):
    frozen = e.closed(seal)
    pin = frozen["bindings"]["assembly"]["original"]
    prev = parity.before(history, pin)
    past = e.original.closed(e.measure.ORIGINAL, pin)
    study = e.STUDY
    external, meta = replay.comparisons(study, past, prev["control"])
    press, docs, photos = e.original.enrollment(study)
    observations = replay.native_rows(study, frozen, docs, photos)
    assert set(observations) == set(external) == {x["id"] for x in docs}
    assert frozen["register"] == replay.hash_cells(replay.stamps())
    flags = replay.exposure.verify(past["bindings"]["inputs"][2])
    baseline = load_rows(r.PRIVATE / "grades.jsonl.gz", prev["ledger"])
    assert sha(r.Y) == read(r.OUT)["targets"]
    references = read(r.Y)
    rows = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(study.archive / (k + ".zip")))
            for k in ("crops", "answers", "pages")
        }
        seen = {k: set() for k in archives}

        def get(kind, stamp):
            raw = replay.verify.verified_bytes(archives[kind], stamp)
            seen[kind].add(stamp)
            return raw

        for n, (doc, answers, photo, base) in enumerate(
            zip(docs, references, photos, baseline, strict=True), 1
        ):
            i = doc["id"]
            calls = observations[i]
            # Every mode must use precisely the same cuts for this view.
            for view in study.views:
                assert len({c["reply"].get("scan") for c in calls if c["format"] == view}) == 1
            record = replay.assess(study, doc, press, calls, answers, photo, external[i], get)
            assert (
                base["id"] == record["id"]
                and base["key"] == record["key"]
                and base["overlap"] == flags[i]
            )
            for k, v in base["scores"].items():
                if k.startswith("qwen-"):
                    assert v == record["scores"][k]
                else:
                    assert k not in record["scores"]
                    record["scores"][k] = v
            record["overlap"] = flags[i]
            rows.append(record)
            if n % 64 == 0:
                print("scored documents", n, flush=True)
        assert all(seen[k] == set(archives[k].namelist()) for k in archives)
    return rows, frozen, prev, meta


def comparisons():
    pairs = list(earlier.claims("new"))
    for a in e.MODES:
        pairs.append((a + "-clean", a + "-jpeg"))
        for view in r.VIEWS:
            field = a + "-" + view
            pairs.append((field, field + "-erased"))
            for suffix in ("", "-spelling", "-joint-hit"):
                pairs.append((field + suffix, "qwen-" + view))
                if a == "runs":
                    for b in ("point", "mean", "joint", "local"):
                        pairs.append((field + suffix, b + "-" + view + suffix))
    return pairs


def summarize(rows, repeats=earlier.REPEATS):
    parts = {}
    samples = {}
    means = {}
    contrast = comparisons()
    for j, key in enumerate(r.NAMES):
        docs = [r for r in rows if r["key"] == key]
        n = len(docs)
        if not n:
            parts[key] = dict(n=0)
            continue
        values, counts = earlier.binary(docs)
        labels = list(values)
        x = np.stack([values[k] for k in labels], 2).astype("f8")
        # Draw whole document IDs, keeping both questions together.
        ix = earlier.reference.draws(n, earlier.SEED["new"] + j, repeats)
        weight = np.array([np.bincount(draw, minlength=n) for draw in ix], dtype="f8") / n
        by_question = weight @ x.mean(1)
        by_article = weight @ x.prod(1)
        dist = {}
        for k, v, w in zip(labels, by_question.T, by_article.T, strict=True):
            dist[k] = v
            counts[k].update(interval=earlier.interval(v), both_interval=earlier.interval(w))
            means.setdefault(k, []).append([counts[k]["rate"], counts[k]["both"] / n])
            samples.setdefault(k, []).append((v, w))
        tests = {}
        for a, b in contrast:
            diff = values[a] - values[b]
            tests[a + "/" + b] = dict(
                delta=float(diff.mean()),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                interval=earlier.interval(dist[a] - dist[b]),
            )
        parts[key] = dict(n=n, scores=counts, comparisons=tests)
    if any(v["n"] == 0 for v in parts.values()):
        return dict(collections=parts, macro=None, comparisons=None)
    assert sum(x["n"] for x in parts.values()) == len(rows)
    draws = {k: np.mean(v, axis=0) for k, v in samples.items()}
    macro = {}
    for k, (a, b) in draws.items():
        rate, both = np.mean(means[k], axis=0)
        macro[k] = dict(
            rate=float(rate),
            both=float(both),
            interval=earlier.interval(a),
            both_interval=earlier.interval(b),
        )
    tests = {
        a + "/" + b: dict(
            delta=macro[a]["rate"] - macro[b]["rate"],
            interval=earlier.interval(draws[a][0] - draws[b][0]),
        )
        for a, b in contrast
    }
    return dict(collections=parts, macro=macro, comparisons=tests)


def clocks(rows):
    audit = earlier.timing(rows)
    # Apply the original pricing procedure separately to each new reader.
    for name in e.MODES:
        data = []
        for d in rows:
            scores = dict(d["scores"])
            for view in r.VIEWS:
                scores["joint-" + view] = scores[name + "-" + view]
            data.append({"scores": scores})
        for k, v in earlier.timing(data).items():
            if k.startswith("joint-"):
                audit[name + k[5:]] = v
            else:
                assert audit[k] == v
    return audit


def decide(all_rows, clock, native, control):
    macro = all_rows["comparisons"]
    groups = all_rows["collections"]

    def bound(key):
        return macro[key]["interval"][0]

    tests = {}
    for b in ("mean", "point", "joint"):
        primary = "runs-jpeg/" + b + "-jpeg"
        clean = "runs-clean/" + b + "-clean"
        tests[b] = dict(
            improves=bound(primary) > 0,
            retains=bound(clean) > -0.03,
            floor=all(
                item["comparisons"][key]["delta"] >= -0.03
                for key, item in product((primary, clean), groups.values())
            ),
        )
    positive = {b: all(t.values()) for b, t in tests.items()}
    gain = positive["mean"] and positive["point"]
    responds = all(bound("runs-" + v + "/runs-" + v + "-erased") > 0 for v in r.VIEWS)
    device = earlier.devices(native, control)
    total = control["parameters"]["learned"]
    assert total == 2127532032
    decisions = {}
    for name in e.MODES:
        views = {}
        for v in r.VIEWS:
            reader = name + "-" + v
            base = "qwen-" + v

            def matched(label):
                return all(
                    d["comparisons"][reader + label + "/" + base]["interval"][0] >= -0.03
                    for d in groups.values()
                )

            x, y = clock[reader], clock[base]
            views[v] = dict(
                generator_reads=bound(base + "/qwen-question") > 0,
                reader_reads=bound(reader + "/" + reader + "-erased") > 0,
                floor=matched(""),
                spelling_floor=matched("-spelling"),
                both_floor=matched("-joint-hit"),
                physical_ratio=y["full"]["median_seconds"] / x["physical"]["median_seconds"],
                full_ratio=y["full"]["median_seconds"] / x["full"]["median_seconds"],
                stable=all(t["calls"] == t["unchanged"] for t in (x, y)),
            )
        quality = all(x["generator_reads"] and x["floor"] for x in views.values())
        size = native["models"][name]["inventory"]["total"]
        fast = all(v["full_ratio"] >= 100 and v["stable"] for v in views.values())
        decisions[name] = dict(
            views=views,
            total=size,
            parameters_ratio=total / size,
            quality=quality,
            matched_100x_weights=quality and total >= size * 100,
            confirmed_100x_latency=quality and fast and device is not None,
        )
    return dict(
        controls=tests,
        primary=gain,
        sensitive=responds,
        deploy=gain and positive["joint"] and responds and native["practice"]["equal"] == 32,
        comparisons=decisions,
        generator=total,
        hardware=device,
    )


def main(seal, history):
    t = perf_counter()
    root = cpu()
    if OUT.exists() or LOG.exists():
        raise FileExistsError("Retain the original measurement")
    records, native, prev, generator = rebuild(seal, history)
    stats = summarize(records)
    other = summarize([d for d in records if not d["overlap"]])
    for k, s in stats["macro"].items():
        if k in prev["all"]["macro"]:
            old = prev["all"]["macro"][k]
            for key in ("rate", "both", "interval", "both_interval"):
                np.testing.assert_allclose(s[key], old[key], atol=2e-13, rtol=0)
    timing = clocks(records)
    for k, x in prev["timing"].items():
        assert timing[k] == x
    outcome = decide(stats, timing, native, generator)
    assert outcome["hardware"] == prev["decision"]["hardware"]
    digest = save_rows(LOG, records)
    assert list(load_rows(LOG, digest)) == records
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(
        OUT,
        dict(
            answers=seal,
            history=history,
            ledger=digest,
            code=sha(__file__),
            counts=len(records),
            all=stats,
            without_pretraining_matches=other,
            decision=outcome,
            draws=earlier.REPEATS,
            seed=earlier.SEED["new"],
            timing=timing,
            cost=cost,
        ),
    )
    print("measured", outcome["primary"], outcome["deploy"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
