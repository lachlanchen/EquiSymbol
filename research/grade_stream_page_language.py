"""Judge stopped answers and translations only after all outputs are sealed."""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np

from research import emit_stream_page_language as emitted
from research import grade_stream_reading_transfer as original
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows

data = emitted.data
PUB = data.OUT / "result.json"
LOCAL = data.ROOT / "marks.jsonl.gz"
HERE = "research/grade_stream_page_language.py"
SEED = 770808
N = 10000
STAT_COUNT = ("exact", "eos", "nonempty", "valid", "missing", "truncated")


def conditions(task):
    if task == "read":
        return (*data.ALL, *("native-" + s for s in data.ALL if not s.endswith(("photo", "combined"))))
    return (*data.TEXT, *("native-" + s for s in data.TEXT))


def contrasts(task):
    pairs = [
        ("field", "typed"),
        ("typed", "omitted"),
        ("field", "swapped"),
        ("typed", "native-typed"),
        ("field", "native-field"),
    ]
    if task == "read":
        pairs.extend(
            [("both", "field"), ("noisy-learned", "clean-learned"), ("noisy-photo", "clean-photo")]
        )
        for style in data.flow.STYLES:
            learned, photo, camera, both = [
                style + "-" + k for k in ("learned", "photo", "camera", "combined")
            ]
            pairs.extend(
                [
                    (learned, "native-" + learned),
                    (learned, photo),
                    (learned, "typed"),
                    (learned, camera),
                    (learned, "swapped"),
                    (photo, "omitted"),
                    (both, learned),
                    (both, photo),
                ]
            )
    return pairs


def separate(lines, mode):
    for z in lines:
        arm = z["arm"]
        if mode == "continuous":
            if not arm.endswith(("-camera-line", "-learned-line")):
                continue
            arm = arm.removesuffix("-line")
        else:
            assert mode == "separate"
            if arm not in (*data.TEXT, "both"):
                continue
        yield dict(z, arm="native-" + arm)


def mark(schedule):
    return [
        dict(id=q["id"], number=q["number"], arm=q["arm"], task=q["task"], answer=q["key"], lost=0)
        for q in schedule
    ]


def get_scores(schedule, replies):
    _, articles, qs, answers, _ = data.old.verify(data.TRANSFER)
    _, _, logs = data.flow.verify(data.PAGES)
    # Only this function opens the reference strings. The generation process
    # consumes precomputed questions and images indexed by digest.
    targets = original.reference(articles)
    a = list(original.scores(mark(schedule), articles, replies, targets))
    a.extend(separate(original.scores(qs, articles, answers, targets), "separate"))
    a.extend(
        separate(original.scores(logs["requests"], articles, logs["replies"], targets), "continuous")
    )
    assert len(a) == 344 * len(conditions("read")) + 256 * len(conditions("translate"))
    return a


def split(rows):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        key = r["task"] + "/" + r["lang"]
        keys = [key] if r["task"] == "read" else [key, key + "/" + r["source"]]
        for name in keys:
            by[name][r["arm"]][r["unit"]].append(r)
    return by


def contrast(delta):
    delta = np.asarray(delta, dtype=np.float64)
    n = len(delta)
    rng = np.random.Generator(np.random.PCG64(SEED))
    distribution = delta[rng.integers(0, n, size=(N, n))].mean(axis=1)
    lo, hi = np.quantile(distribution, (0.025, 0.975))
    return dict(
        n=n,
        difference=float(delta.mean()),
        lower=float(lo),
        upper=float(hi),
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def summarize(rows):
    reports = {}
    for key, methods in split(rows).items():
        role = key.split("/")[0]
        units = sorted(methods["typed"])
        assert set(methods) == set(conditions(role))
        scores = {}
        summaries = {}
        for name in conditions(role):
            groups = methods[name]
            is_read = role == "read"
            assert sorted(groups) == units
            assert all([q["number"] for q in groups[u]] == ([0, 1] if is_read else [0]) for u in units)
            flat = [q for u in units for q in groups[u]]
            totals = {k: sum(q[k] for q in flat) for k in STAT_COUNT}
            averages = ("f1",) if is_read else ("chrf", "donor")
            averages = {k: float(np.mean([q[k] for q in flat])) for k in averages}
            primary = "exact" if is_read else "chrf"
            indicators = np.array([[q[primary] for q in groups[u]] for u in units], dtype=np.float64)
            scores[name] = dict(primary=indicators.mean(axis=1))
            if is_read:
                scores[name].update(
                    both=indicators.min(axis=1),
                    f1=np.array([sum(q["f1"] for q in groups[u]) / 2 for u in units]),
                )
                totals["both"] = int(scores[name]["both"].sum())
            summaries[name] = dict(n=len(flat), **totals, **averages)
        effects = {
            a + "/" + b: {k: contrast(scores[a][k] - scores[b][k]) for k in scores[a]}
            for a, b in contrasts(role)
        }
        reports[key] = dict(units=len(units), methods=summaries, compare=effects)
    assert {"read/en", "read/zh", "translate/en", "translate/zh"}.issubset(reports)
    return reports


def decide(summary):
    def clears(a, b):
        return all(
            summary["read/" + lang]["compare"][a + "/" + b]["primary"]["lower"] > 0
            for lang in ("en", "zh")
        )

    return dict(
        beats_native=clears("noisy-learned", "native-noisy-learned"),
        beats_photograph=clears("noisy-learned", "noisy-photo"),
        combined=clears("noisy-combined", "noisy-learned"),
    )


def main(pin):
    clock = perf_counter()
    unit = cpu()
    if PUB.exists() or LOCAL.exists():
        raise FileExistsError("Keep original grading")
    _, schedule, _, replies = emitted.verified(pin)
    lines = get_scores(schedule, replies)
    summary = summarize(lines)
    decision = decide(summary)
    local = save_rows(LOCAL, lines)
    assert sha(emitted.FREEZE) == pin and sha(data.CARD) == emitted.PIN
    report = dict(
        freeze=pin,
        inputs=emitted.PIN,
        marks=local,
        script=sha(HERE),
        scoring=sha(original.HERE),
        n=len(lines),
        seed=SEED,
        draws=N,
        summary=summary,
        decision=decision,
        primary=decision["beats_native"] and decision["beats_photograph"],
        cost=receipt(unit, clock),
    )
    write(PUB, report)
    print(sha(PUB), decision, report["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
