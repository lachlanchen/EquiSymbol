"""Score the closed ink runs against the first answer and all retained alternatives."""

from base64 import b64decode
from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from rapidfuzz.distance import Levenshtein

from . import study as s, release as a, collection as d, passages as h
from .study import c
from .release import r


def page(x):
    return "page_" + x


EVIDENCE = tuple(page(k) for k in d.ALL)
PAIRS = {
    "evidence": ("page_predict", ("page_original", "page_overlap", "page_other")),
    "writing": ("write_predict", ("write_original", "write_overlap", "lead_predict")),
    "quotation": (
        "say_predict",
        ("transfer", "lead_predict", "write_predict", "say_other"),
    ),
    "latent_evidence": ("page_predict", ("page_control",)),
    "latent_writing": ("write_predict", ("write_control",)),
    "latent_quotation": ("say_predict", ("say_control",)),
    "control_location": ("page_control", ("page_original", "page_overlap")),
    "control_writing": (
        "write_control",
        ("write_original", "write_overlap", "lead_control"),
    ),
    "control_quotation": ("say_control", ("transfer", "lead_control", "write_control")),
    "condition": ("write_predict", ("write_other",)),
}
ALL = (*EVIDENCE, *a.METHODS)
DRAWS = 10000


def restore(pin):
    """No target load until both sets of weights and all modalities authenticate."""
    closure = s.read("seal", pin)
    raw, sel, data, picks, answers, table, known = a.dataflow(closure["write"])
    assert raw["outputs"] == closure["outputs"] == len(answers) * len(a.METHODS)
    for mode, fit in sel["fits"].items():
        checkpoint = s.read(mode, fit)
        s.file(checkpoint, mode + ".safetensors")
    surfaces = {}
    with ZipFile(s.file(closure, "ink.zip")) as z:
        assert len(z.namelist()) == closure["members"]
        for item in s.records(closure, "packets.gz"):
            physical = r.archive(z, item)
            assert (
                c.digest(physical) == item["display"]
                and item["display"] not in surfaces
            )
            surfaces[item["display"]] = physical
    assert len(surfaces) == closure["distinct"]
    for row, pick, written in zip(data.rows, picks, answers, strict=True):
        for method, rec, raw_reply in a.reconstruct(
            data, row, pick, written, table, known
        ):
            assert surfaces[rec["display"]] == raw_reply
    print(len(surfaces), "distinct pictures checked before opening targets", flush=True)
    return data, answers, surfaces, picks


def match(y, targets, out, stop):
    complete = stop != "cap"
    scores = {
        v: 1.0 - Levenshtein.distance(v, out) / max(len(v), len(out)) for v in targets
    }
    return dict(
        exact=int(complete and y == out),
        any=int(complete and out in scores),
        edit=scores[y],
        best_edit=max(scores.values()),
        ends=int(complete),
        length=len(out),
    )


def assess(data, answers, surfaces, picks):
    marks = h.Marks(data.images)
    texts = {k: marks.physical(b) for k, b in surfaces.items()}
    for row, item, key, decision in zip(
        data.rows, answers, s.records(data.meta, "answers.gz"), picks, strict=True
    ):
        assert row["id"] == key["id"] == item["id"]
        y = marks.physical(b64decode(key["canonical"], validate=True))
        alts = [
            marks.physical(b64decode(v, validate=True)) for v in key["alternatives"]
        ]
        assert 0 < len(y) <= 48 and y in alts
        metrics = {}
        pages = row["windows"]
        for kind, j in item["chosen"].items():
            selected = pages[j]
            metrics[page(kind)] = dict(
                exact=int(y in selected), any=int(any(v in selected for v in alts))
            )
        for name, arm in item["arms"].items():
            metrics[name] = match(y, alts, texts[arm["display"]], arm["stop"])
        coverage = dict(
            in_window=int(any(y in p for p in pages)),
            any_window=int(any(v in p for v in alts for p in pages)),
            windows=len(pages),
            exact_marks=len(y),
        )
        assert set(metrics) == set(ALL)
        for name in d.CASES:
            quote = metrics["say_" + name]
            assert (
                quote["exact"] <= coverage["in_window"]
                and quote["any"] <= coverage["any_window"]
            )
            coverage["distinct_" + name] = int(
                decision[name]["window"] != decision[name]["evidence"]
            )
        yield dict(
            panel=row["panel"],
            i=row["i"],
            collection=row["collection"],
            clean=row["clean"],
            target=c.digest(b64decode(key["canonical"])),
            coverage=coverage,
            values=metrics,
        )


def overview(rows):
    arms = {}
    for key in ALL:
        stats = Counter()
        for x in rows:
            stats.update(x["values"][key])
        for metric in ("edit", "best_edit"):
            if metric in stats:
                stats[metric] /= len(rows)
        arms[key] = dict(stats)
    stats = Counter()
    for x in rows:
        stats.update(x["coverage"])
    return dict(n=len(rows), coverage=dict(stats), summary=arms)


def contrast(rows):
    diff = {}
    for group, (label, comparators) in PAIRS.items():
        for other in comparators:
            for metric in (
                ("exact", "any")
                if label in EVIDENCE
                else ("exact", "any", "edit", "best_edit")
            ):
                k = label + "-" + other + "/" + metric
                diff[k] = np.asarray(
                    [
                        x["values"][label][metric] - x["values"][other][metric]
                        for x in rows
                    ],
                    float,
                )
    values = np.asarray(list(diff.values())).T
    rs = np.random.Generator(np.random.PCG64(s.SEED))
    n = len(rows)
    samples = rs.integers(n, size=(DRAWS, n))
    repeats = np.asarray([np.bincount(r, minlength=n) for r in samples], float)
    lo, hi = np.percentile(repeats @ values / n, [2.5, 97.5], axis=0)
    return {
        k: dict(
            mean=float(arr.mean()),
            gains=int((arr > 0).sum()),
            losses=int((arr < 0).sum()),
            interval=[float(lo[j]), float(hi[j])],
        )
        for j, (k, arr) in enumerate(diff.items())
    }


def report(rows):
    results = {}
    for panel in s.PANELS:
        group = h.matches(rows, panel)
        body = overview(group)
        body["paired"] = contrast(group)
        keep = [x for x in group if x["clean"]]
        body["restricted"] = (
            dict(**overview(keep), paired=contrast(keep)) if keep else None
        )
        body["collections"] = {
            name: overview([x for x in group if x["collection"] == name])
            for name in ("zhidao", "search")
            if any(x["collection"] == name for x in group)
        }
        results[panel] = body
    return results


def decide(held):
    passed = {}
    for category, (first, others) in PAIRS.items():
        passed[category] = held["n"] >= 512 and all(
            held["paired"][first + "-" + other + "/exact"]["interval"][0] > 0
            for other in others
        )
    return dict(
        outcomes=passed,
        eligible=bool(
            passed["quotation"] and held["summary"]["say_predict"]["exact"] >= 20
        ),
    )


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.path("seal"), *a.SOURCES)
    data, answers, surfaces, picks = restore(pin)
    rows = list(assess(data, answers, surfaces, picks))
    results = report(rows)
    decision = decide(results["further"])
    for k, v in results.items():
        print(k, v["n"], {m: g["exact"] for m, g in v["summary"].items()}, flush=True)
    print(decision, flush=True)
    files = {"metrics.gz": c.rows(s.W / "metrics.gz", rows)}
    s.publish(
        "result",
        t,
        b,
        files=files,
        seal=pin,
        questions=len(rows),
        draws=DRAWS,
        seed=s.SEED,
        panels=results,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
