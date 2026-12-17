"""Compare devices separately and evaluate installed machines against original documents."""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import os
import sys

from research.evidence_geometry import generator, reserve as r
from research.normalized_reading import grade as paired
from research.reading_confirmation import questions as judge
from research.context_words import reserve as fonts
from research.visual_reading import replay
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from . import pack as p, probe as q

PREVIOUS = "61e74b636d3abfae20b8b165fe8b0aa3aab19f588e60121e69cc01041e992fe5"
CONTROL = "a38488eb35c60060718f48c534e18b110e3f261d9c3687d3064765aabec9c503"
OUT = p.PUBLIC / "result.json"


def opened(mode, pin):
    out, folder = q.paths(mode)
    assert sha(out) == pin
    data = read(out)
    b = data["bindings"]
    bindings, fresh = q.bind(mode, b["pack"], b["fresh"], b["questions"])
    assert b == bindings
    assert data["files"] == {
        f: sha(folder / f) for f in ("crops.zip", "answers.zip", "pen.json", "calls.gz")
    }
    assert tuple(data["models"]) == (("original", "travel") if mode == "cpu" else ("travel",))
    return data, folder, fresh


def compare(a, b):
    assert a["length"] == b["length"] and a["question"] == b["question"]
    flags = dict(
        status=("error", "reason"),
        cuts=("scan",),
        location=("left", "right"),
        image=("evidence", "observed"),
        ink=("visual", "visible"),
        spelling=("spelling", "holes"),
    )
    d = {k: all(a.get(field) == b.get(field) for field in fields) for k, fields in flags.items()}
    d["joint"] = all(d.values())
    d["complete"] = bool(d["joint"] and not a["error"])
    d["numerical"] = a == b
    common = a["error"] is None and b["error"] is None
    drift = abs(a["score"] - b["score"]) if common else None
    return d, drift


def check_rows(mode, folder, x, prior, docs, photos):
    emitted = iter(load_rows(folder / "calls.gz", x["files"]["calls.gz"]))

    def original():
        if mode == "cpu":
            return emitted
        old = q.stock.paths("fresh")[1]
        return (
            e for e in load_rows(old / "calls.gz", prior["files"]["calls.gz"]) if e["camera"] == "bound"
        )

    answers = defaultdict(list)
    for arm, src in (("bound", original()), ("travel", emitted)):
        collect = []
        actual = "original" if mode == "cpu" and arm == "bound" else arm
        for meta in q.stock.work(docs, photos, actual):
            row = next(src)
            assert row == meta | replay.price(row) | dict(reply=row["reply"])
            collect.append(row)
            answers[row["id"]].append(row | dict(camera=arm, timing=[]))
        assert len(collect) == 2856
        if mode == "cuda" or arm == "travel":
            assert next(src, None) is None
    counts = Counter()
    groups = defaultdict(Counter)
    worst = drifted = unpaired = 0

    def pair(key, left, right):
        nonlocal worst, drifted, unpaired
        fields = ["ordinal", "slot", "format", "condition", "question", "raster"]
        assert all(left[k] == right[k] for k in fields)
        d, error = compare(left["reply"], right["reply"])
        for dest in (counts, groups[key], groups[left["condition"]], groups[left["format"]]):
            dest["total"] += 1
            dest.update({k: int(v) for k, v in d.items()})
        if error is None:
            unpaired += 1
        else:
            worst = max(worst, error)
            drifted += int(error > 0)

    for rec in docs:
        base = answers[rec["id"]]
        for a, b in zip(base[:8], base[8:], strict=True):
            pair(rec["key"], a, b)
    return answers, dict(
        agreements=dict(counts),
        groups={k: dict(v) for k, v in groups.items()},
        changed_score=drifted,
        no_two_scores=unpaired,
        absolute_score_max=worst,
    )


def pen_check(directory, local, seen):
    samples = read(directory / "pen.json")
    assert all(len(x) == 32 for x in samples.values())
    matches = Counter()
    for j, (a, b) in enumerate(zip(samples["original"], samples["travel"], strict=True)):
        assert a["ordinal"] == b["ordinal"] == j and a["prompt"] == b["prompt"]
        for s in (a, b):
            assert len(replay.verify.verified_bytes(local, s["stream"])) == s["bytes"]
            seen.add(s["stream"])
        keys = ("stream", "stop", "action_count", "status")
        matches.update({k: int(a[k] == b[k]) for k in keys})
        matches["joint"] += int(all(a[k] == b[k] for k in keys))
    return dict(
        agreements=dict(matches),
        prompts=len(samples["travel"]),
        output={
            k: dict(
                bytes=sum(r["bytes"] for r in xs),
                stops=dict(Counter(r["stop"] for r in xs)),
                seconds=sum(r["ns"] for r in xs) / 1e9,
                actions=sum(r["action_count"] for r in xs),
            )
            for k, xs in samples.items()
        },
    )


def grade(mode, data):
    x, folder, prior = data
    b = x["bindings"]
    plan = prior["bindings"]["plan"]
    _, docs = q.stock.q.inputs(plan)
    photos = read(q.stock.q.LEDGER)
    replies, status = check_rows(mode, folder, x, prior, docs, photos)
    larger, comparisons, clock = generator.check(CONTROL)
    assert larger["bindings"]["deployment"] == b["fresh"] and larger["bindings"]["plan"] == plan
    answers = defaultdict(list)
    for row in comparisons:
        answers[row["id"]].append(row | dict(timing=[]))
    assert (
        sha(r.OUT) == read(q.stock.q.OUT)["bindings"]["selection"] and sha(r.Y) == read(r.OUT)["targets"]
    )
    labels = {x["id"]: x for x in read(r.Y)}
    # The availability screen preceded rendering and preserved the wider label pool.
    assert len(labels) == read(r.OUT)["passages"] == 448
    eligible = {doc["id"] for doc in docs}
    assert len(eligible) == len(docs) == 357 and eligible.issubset(labels)
    assert eligible == set(answers) == set(replies) == {p["id"] for p in photos}
    machines = {
        (k, v): fonts.printer(("en" if k == "de" else k), v) for k in ("en", "de", "zh") for v in r.VIEWS
    }
    rows = []
    with ExitStack() as stack:

        def table(path):
            return stack.enter_context(ZipFile(path))

        local = {k: table(folder / (k + ".zip")) for k in ("answers", "crops")}
        prior = {k: table(q.stock.archive("fresh", k)) for k in ("answers", "crops", "pages")}
        seen = defaultdict(set)

        def get(k, code):
            if k != "pages" and code in local[k].NameToInfo:
                seen[k].add(code)
                return replay.verify.verified_bytes(local[k], code)
            assert k == "pages" or mode == "cuda"
            return replay.verify.verified_bytes(prior[k], code)

        status["pen"] = pen_check(folder, local["answers"], seen["answers"]) if mode == "cpu" else None
        for j, (doc, photo) in enumerate(zip(docs, photos, strict=True)):
            key = doc["id"]
            assert all(
                row["reply"].get(name) is None or row["reply"][name] in local[k].NameToInfo
                for row in replies[key]
                if mode == "cpu" or row["camera"] == "travel"
                for k, name in (("answers", "visual"), ("answers", "evidence"), ("crops", "scan"))
            )
            rows.append(
                judge.score_article(doc, labels[key], photo, answers[key], replies[key], machines, get)
            )
            if j % 64 == 63:
                print(mode, j + 1, flush=True)
        for k in local:
            assert seen[k] == set(local[k].namelist()) and len(seen[k]) == len(local[k].namelist())
    # Reuse the associated bilingual bootstrap including an untouched complete pair per draw.
    status["grades"] = save_rows(p.LOCAL / (mode + "-grades.gz"), rows)
    stats = paired.estimate(rows, ("bound", "travel"), fresh=True)
    intervals = p.LOCAL / (mode + "-intervals.json")
    assert not intervals.exists()
    write(intervals, stats)
    status["intervals"] = sha(intervals)
    status["collections"] = {
        k: dict(n=cell["n"], seed=cell["seed"], scores=retained(cell["rates"]))
        for k, cell in stats["collections"].items()
    }
    status["bilingual"] = retained(stats["macro"]["bilingual"])
    # Evaluate the original condition separately on each main domain, in each print.
    status["quality_ok"] = all(
        stats["collections"][k]["rates"]["vs-bound-travel-" + v + ":" + target]["value"] >= -0.01
        for v in r.VIEWS
        for target in ("exact", "spelling")
        for k in r.BILINGUAL
    )
    return status


def retained(rates):
    return {
        k + ":" + m + suffix: rates[k + ":" + m + suffix]
        for v in r.VIEWS
        for k in ["bound-" + v, "travel-" + v, "vs-bound-travel-" + v, "travel-" + v + "-erased"]
        for m in ("exact", "spelling", "both_criteria")
        for suffix in ("", ":pair")
    }


def decide(size, tests):
    assert set(tests) == {"cpu", "cuda"}
    strict = True
    accept = True
    for row in tests.values():
        counts = row["agreements"]
        assert counts["total"] == 2856 and counts["complete"] <= counts["joint"]
        strict &= counts["joint"] == counts["total"]
        accept &= (
            counts["joint"] * 100 >= counts["total"] * 99
            and counts["complete"] * 100 >= counts["total"] * 99
            and row["quality_ok"]
        )
    pen = tests["cpu"]["pen"]["agreements"]["joint"] == 32
    return dict(
        strict_reading=bool(strict),
        reader=bool(size and accept),
        writing_identical=bool(pen),
        both=bool(size and accept and pen),
    )


def main(cpu, cuda, old):
    start = perf_counter()
    cg = p.bounds(6, False)
    assert old == PREVIOUS == sha(r.PUBLIC / "result.json") and not OUT.exists()
    result = read(r.PUBLIC / "result.json")
    items = {mode: opened(mode, digest) for mode, digest in (("cpu", cpu), ("cuda", cuda))}
    b = items["cpu"][0]["bindings"]
    assert all(
        {k: x[0]["bindings"][k] for k in ("pack", "fresh", "questions")}
        == {k: b[k] for k in ("pack", "fresh", "questions")}
        for x in items.values()
    )
    assert b["fresh"] == result["native"] and result["generator"] == CONTROL
    package = p.selection(b["pack"])
    tests = {mode: grade(mode, item) for mode, item in items.items()}
    decision = decide(package["fits"], tests)
    write(
        OUT,
        dict(
            bindings=dict(
                cpu=cpu,
                cuda=cuda,
                reference=old,
                pack=b["pack"],
                grade=sha(__file__),
                replay=sha(replay.__file__),
                quality=sha(judge.__file__),
                statistics=sha(paired.__file__),
            ),
            tests=tests,
            decision=decision,
            ratio=package["ratio"],
            bytes=package["complete"],
            cost=p.receipt(cg, start),
        ),
    )
    print("terminal", decision, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
