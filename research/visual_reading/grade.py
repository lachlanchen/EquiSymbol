"""Whole-document contrasts, query performance and speed at matched measured quality."""

from __future__ import annotations
from collections import Counter
from itertools import product
import sys
from time import perf_counter

import numpy as np

from research.emit_stream_inline import cpu, receipt
from research.answer_transfer import grade as reference
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import emit, replay, reserve as r


REPEATS = 10000
SEED = {"new": 602920, "prior": reference.SEED}
CODE = sorted(
    set(
        (
            *emit.CODE,
            *replay.earlier.CODE,
            "research/visual_reading/grade.py",
            "research/visual_reading/replay.py",
            "research/visual_reading/requests.py",
            "research/visual_reading/generator.py",
            "research/visual_reading/exposure.py",
        )
    )
)


def interval(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def claims(phase):
    """Paired contrasts in the direction given by the first system."""
    if phase == "prior":
        arms = ["joint", "local", "blocked", "rotated"]
        aligned = [a + "-clean" for a in arms]
        return [(aligned[0], k) for k in aligned[1:]] + [(k, k + "-erased") for k in aligned]
    generator = [("qwen-" + k, "qwen-question") for k in r.VIEWS]
    tests = [("joint-" + k, "local-" + k) for k in r.VIEWS]
    for camera in ("joint", "local"):
        tests.append((camera + "-clean", camera + "-jpeg"))
        for view in r.VIEWS:
            route = camera + "-" + view
            tests.extend(
                [
                    (route, route + "-erased"),
                    (route, "qwen-" + view),
                    (route + "-spelling", "qwen-" + view),
                    (route + "-joint-hit", "qwen-" + view),
                    ("glyph", route),
                ]
            )
    return [*generator, *tests, ("glyph", "glyph-erased"), ("qwen-clean", "qwen-jpeg")]


def binary(data):
    arms = list(data[0]["scores"])
    assert all(list(d["scores"]) == arms for d in data)
    choices = {}
    counts = {}

    def collect(name, out):
        values = np.asarray(out, dtype=np.int8)
        assert values.shape == (len(data), 2) and values.min() >= 0 and values.max() <= 1
        both = values.prod(1)
        choices[name] = values
        counts[name] = dict(
            n=int(values.size),
            hits=int(values.sum()),
            rate=float(values.mean()),
            both=int(both.sum()),
            neither=int((values.sum(1) == 0).sum()),
            documents=len(data),
        )

    for k in arms:
        replies = [d["scores"][k] for d in data]
        assert all([x["slot"] for x in y] == [0, 1] for y in replies)

        def field(f):
            return [[int(x[f]) for x in pair] for pair in replies]

        collect(k, field("exact"))
        counts[k]["strict"] = sum(map(sum, field("strict")))
        if k.startswith("qwen-"):
            for f in ("unique", "eos", "empty", "unsupported", "on_page"):
                counts[k][f] = sum(map(sum, field(f)))
        else:
            counts[k]["failed"] = dict(Counter(x["failed"] or "none" for row in replies for x in row))
            counts[k]["reachable"] = sum(map(sum, field("reachable")))
            counts[k]["has_unknown"] = sum(bool(x["holes"]) for row in replies for x in row)
            counts[k]["changed_address"] = sum(x["sites"] != y["sites"] for x, y in replies)
            collect(k + "-spelling", field("spelling"))
            collect(k + "-joint-hit", field("both_criteria"))
    return choices, counts


def summarize(groups, phase, draws=REPEATS):
    cohorts = {}
    samples = {}
    averages = {}
    both_samples = {}
    both_rates = {}
    contrasts = claims(phase)
    for j, name in enumerate(r.NAMES):
        docs = [d for d in groups if d["key"] == name]
        if not docs:
            cohorts[name] = dict(n=0)
            continue
        n = len(docs)
        selections, counts = binary(docs)
        keys = list(selections)
        # Each random index chooses both questions. Accumulate multiplicities
        # in double precision to share exactly one random draw among all systems.
        ix = reference.draws(n, SEED[phase] + j, draws)
        mult = np.zeros((draws, n), np.float64)
        np.add.at(mult, (np.arange(draws)[:, None], ix), 1)
        assert np.all(mult.sum(1) == n)
        column = np.stack([selections[k] for k in keys], axis=2)
        means = mult @ column.mean(1) / n
        all_right = mult @ column.prod(1, dtype=np.float64) / n
        sample = {}
        for i, k in enumerate(keys):
            sample[k] = means[:, i]
            counts[k]["interval"] = interval(sample[k])
            counts[k]["both_interval"] = interval(all_right[:, i])
            samples.setdefault(k, []).append(sample[k])
            averages.setdefault(k, []).append(counts[k]["rate"])
            both_samples.setdefault(k, []).append(all_right[:, i])
            both_rates.setdefault(k, []).append(counts[k]["both"] / n)
        tests = {}
        for a, b in contrasts:
            diff = selections[a] - selections[b]
            tests[a + "/" + b] = dict(
                delta=float(diff.mean()),
                interval=interval(sample[a] - sample[b]),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )
        optics = {}
        for camera in docs[0]["sensors"]:
            totals = Counter()
            for d in docs:
                totals.update(d["sensors"][camera])
            optics[camera] = dict(
                **totals,
                visible_error=totals["visible_edits"] / totals["ink"],
                literal_recovery=totals["recovered"] / totals["ink"],
            )
        cohorts[name] = dict(n=n, scores=counts, comparisons=tests, camera=optics)
    if any(c["n"] == 0 for c in cohorts.values()):
        return dict(collections=cohorts, macro=None, comparisons=None)
    assert sum(c["n"] for c in cohorts.values()) == len(groups)
    combined = {k: np.mean(v, axis=0) for k, v in samples.items()}
    macro = {
        k: dict(
            rate=float(np.mean(averages[k])),
            interval=interval(s),
            both=float(np.mean(both_rates[k])),
            both_interval=interval(np.mean(both_samples[k], axis=0)),
        )
        for k, s in combined.items()
    }
    comparisons = {
        a + "/" + b: dict(
            delta=macro[a]["rate"] - macro[b]["rate"], interval=interval(combined[a] - combined[b])
        )
        for a, b in contrasts
    }
    return dict(collections=cohorts, macro=macro, comparisons=comparisons)


def timing(records):
    result = {}
    systems = ("qwen", "joint", "local")
    for k, view in product(systems, r.VIEWS):
        name = k + "-" + view
        selected = [s for d in records for s in d["scores"][name] if s["timing"]]
        assert len(selected) == 128
        assert all([t["sweep"] for t in row["timing"]] == [0, 1, 2] for row in selected)
        calls = [t for s in selected for t in s["timing"]]

        def measures(field):
            duration = np.array([x[field] for x in calls], np.float64).reshape(-1, 3)
            by_pass = duration.sum(0) / 1e9
            assert (duration > 0).all()
            return dict(
                seconds=by_pass.tolist(),
                median_seconds=float(np.median(by_pass)),
                median_ms=float(np.median(duration) / 1e6),
                p95_ms=float(np.percentile(duration, 95) / 1e6),
                p99_ms=float(np.percentile(duration, 99) / 1e6),
            )

        cost = dict(
            calls=len(calls),
            questions=len(selected),
            original=sum(int(x["exact"]) for x in selected),
            exact=sum(int(x["exact"]) for x in calls),
            unchanged=sum(int(x["identical"]) for x in calls),
            full=measures("ns"),
        )
        if k != "qwen":
            cost.update(
                physical=measures("physical"),
                spelling=sum(int(x["spelling"]) for x in calls),
                both_criteria=sum(int(x["both_criteria"]) for x in calls),
            )
        result[name] = cost
    return result


def devices(native, generator):
    readings = [native["before"], *generator["energy"]]
    for doc in native["models"].values():
        readings.extend(doc["energy"])
    if any(len(r.get("boards", ())) != 1 for r in readings):
        return None
    ids = {d["boards"][0]["uuid"] for d in readings}
    return ids.pop() if len(ids) == 1 else None


def decide(phase, study, native, gen, times):
    tests = study["comparisons"]
    groups = study["collections"]

    def positive(key):
        return tests[key]["interval"][0] > 0

    def floor(key):
        return min(v["comparisons"][key]["delta"] for v in groups.values())

    if phase == "prior":
        first = "joint-clean/blocked-clean"
        second = "joint-clean/rotated-clean"
        return dict(
            context=positive(first) and positive(second) and floor(first) >= -0.03,
            joint_vs_local=positive("joint-clean/local-clean"),
        )
    passes = {}
    device = devices(native, gen)
    parameters = gen["parameters"]["learned"]
    assert parameters == 2127532032
    for camera in ("joint", "local"):
        groups_pass = {}
        identical = True
        for view in r.VIEWS:
            label = camera + "-" + view
            ref = "qwen-" + view
            measured = times[label]
            other = times[ref]
            identical &= all(t["unchanged"] == t["calls"] for t in (measured, other))

            def competitive(which):
                tag = label + which + "/" + ref
                return all(d["comparisons"][tag]["interval"][0] >= -0.03 for d in groups.values())

            anchor = positive(ref + "/qwen-question")
            quality = competitive("")
            groups_pass[view] = dict(
                sensitive=positive(label + "/" + label + "-erased"),
                generator_reads=anchor,
                physical_floor=quality,
                spelling_floor=competitive("-spelling"),
                both_floor=competitive("-joint-hit"),
                matched=anchor and quality,
                full_ratio=other["full"]["median_seconds"] / measured["full"]["median_seconds"],
                physical_ratio=other["full"]["median_seconds"] / measured["physical"]["median_seconds"],
            )
        size = native["models"][camera]["inventory"]["total"]
        quality = all(x["matched"] for x in groups_pass.values())
        faster = all(x["full_ratio"] >= 100 for x in groups_pass.values())
        passes[camera] = dict(
            views=groups_pass,
            total=size,
            parameters_ratio=parameters / size,
            quality=quality,
            matched_100x_weights=quality and parameters >= 100 * size,
            confirmed_100x_latency=quality and faster and identical and device is not None,
        )

    def improvement(view):
        k = "joint-" + view + "/local-" + view
        return positive(k) and floor(k) >= -0.03

    clean = improvement("clean")
    compressed = improvement("jpeg")
    return dict(
        camera=clean,
        compressed=compressed,
        robustness=clean
        and compressed
        and all(v["sensitive"] for v in passes["joint"]["views"].values()),
        generator=parameters,
        hardware=device,
        models=passes,
    )


def main(phase, pin, control):
    start = perf_counter()
    root = cpu()
    study = emit.STUDIES[phase]
    out = study.public / "result.json"
    path = study.private / "grades.jsonl.gz"
    if out.exists() or path.exists():
        raise FileExistsError("Retain every authentic assessment")
    sig = {k: sha(k) for k in CODE}
    native, gen, records = replay.verify_all(study, pin, control)
    rates = summarize(records, phase)
    if phase == "new":
        clean = summarize([d for d in records if not d["overlap"]], phase)
        clocks = timing(records)
    else:
        clean = clocks = None
    decision = decide(phase, rates, native, gen, clocks)
    assert sig == {k: sha(k) for k in CODE}
    digest = save_rows(path, records)
    assert records == list(load_rows(path, digest))
    write(
        out,
        dict(
            study=phase,
            answers=pin,
            control=control,
            counts=len(records),
            ledger=digest,
            code=sig,
            seed=SEED[phase],
            draws=REPEATS,
            all=rates,
            without_pretraining_matches=clean,
            timing=clocks,
            models=native["models"],
            generator=None
            if gen is None
            else dict(
                parameters=gen["parameters"],
                storage=gen["storage"],
                peak=gen["cost"]["allocated"],
                load=gen["load"],
            ),
            decision=decision,
            cost=receipt(root, start),
        ),
    )
    print("graded", phase, decision, sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
