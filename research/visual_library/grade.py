"""Paired, family-level evaluation after the original ink has been authenticated."""

from collections import Counter
import sys

import numpy as np

from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import volume as v
from . import capture, ledger, choose as d

SCORE = d.E / "result.json"
KEYS = ("en", "zh")
DRAWS = 10_000
SEED = 1_200_360


def verify_key(book, public, secret):
    if public != d.pack(secret):
        raise ValueError("Mismatched input projection")
    table, _ = v.table(book, book.lookup(public["title"]))
    assert [row.ink.digest for row in table.rows] == secret["rows"]
    groups = set()
    for q in secret["questions"]:
        rows = [table.rows[i - 1] for i in q["address"]]
        if (
            [s.ink.digest for s in rows] != q["marks"]
            or [s.field for s in rows] != q["fields"]
            or not all(1 <= i <= len(table.rows) for i in q["address"])
        ):
            raise ValueError("Different physical key")
        groups.add((q["zh"], q["variant"]))
    assert groups == {(0, 0), (0, 1), (1, 0), (1, 1)}


def score_turn(key, q, turn):
    header = turn["title"]["record"]
    exact = bool(header["valid"] and header["text"] == key["title"])
    hit = bool(header["valid"] and v.normalized(header["text"]) == key["catalogue"])
    if hit and (
        turn["status"] != "opened"
        or turn["views"]["actual"]["input"]["rgb"] != key["images"]["clear"]
    ):
        raise ValueError("An addressed headword did not yield the authenticated page")
    result = dict(
        zh=q["zh"],
        variant=q["variant"],
        title=hit,
        verbatim=exact,
        head_stop=header["stop"],
        status=turn["status"],
        views={},
    )
    goal = q["marks"]
    historical = [j for j, k in enumerate(q["fields"]) if k in v.STAGES]
    for name in ledger.VIEWS:
        entry = turn["views"][name]
        data = None if entry is None else entry["answer"]
        marks = [] if data is None else data["marks"]
        stop = "absent" if data is None else data["stop"]
        positions = [
            j < len(marks) and marks[j] == value for j, value in enumerate(goal)
        ]
        eligible = hit or name != "actual"
        right = bool(eligible and marks == goal and stop == "stop")
        result["views"][name] = dict(
            stop=stop,
            success=right,
            ink_only=marks == goal,
            positions=positions,
            strict_positions=[ok and eligible for ok in positions],
            historical=len(historical),
            emitted=len(marks),
            requested=len(goal),
            drawings=sum(eligible and positions[j] for j in historical),
            reversed=bool(len(historical) == 2 and marks[:2] == goal[:2][::-1]),
            sequence=c.digest(c.orjson.dumps([marks, stop])),
        )
    return result


def results(key, cases):
    assert len(cases) == 4
    turns = [
        score_turn(key, q, t) for q, t in zip(key["questions"], cases, strict=True)
    ]
    data = {}
    for j, lang in enumerate(KEYS):
        both = sorted((t for t in turns if t["zh"] == j), key=lambda k: k["variant"])
        assert [t["variant"] for t in both] == [0, 1]
        comparison = {}
        for view in ledger.VIEWS:
            a, b = [r["views"][view] for r in both]
            comparison[view] = dict(
                right=int(a["success"] and b["success"]),
                changed=int(a["sequence"] != b["sequence"]),
            )
        data[lang] = comparison
    return {
        "family": key["family"],
        "rank": key["rank"],
        "pool": key["pool"],
        "kind": key["kind"],
        "paired": data,
        "turns": turns,
    }


def totals(items, languages=KEYS):
    turns = [q for r in items for q in r["turns"] if KEYS[q["zh"]] in languages]
    result = dict(
        requests=len(turns),
        families=len(items),
        titles=sum(t["title"] for t in turns),
        verbatim=sum(t["verbatim"] for t in turns),
        status=Counter(t["status"] for t in turns),
        head_stop=Counter(t["head_stop"] for t in turns),
        paired=len(items) * len(languages),
    )
    for view in ledger.VIEWS:
        pairs = [item["paired"][k][view] for item in items for k in languages]
        one = [r["views"][view] for r in turns]
        counts = {
            name: sum(v[name] for v in one)
            for name in (
                "success",
                "ink_only",
                "historical",
                "drawings",
                "emitted",
                "requested",
                "reversed",
            )
        }
        result[view] = dict(
            **counts,
            at_position=sum(sum(v["strict_positions"]) for v in one),
            ink_at_position=sum(sum(v["positions"]) for v in one),
            paired=sum(p["right"] for p in pairs),
            changed=sum(p["changed"] for p in pairs),
            stop=Counter(v["stop"] for v in one),
        )
    return result


def compare(values, draws, positive, negative):
    (a, k), (b, h) = positive, negative
    deltas = np.asarray(
        [
            [
                (r["paired"][lang][k]["right"] - s["paired"][lang][h]["right"])
                for lang in KEYS
            ]
            for r, s in zip(values[a], values[b], strict=True)
        ],
        dtype=float,
    )
    point = deltas.mean(1)
    lower, upper = np.quantile(point[draws].mean(1), [0.025, 0.975])
    return dict(
        gains=int((deltas > 0).sum()),
        losses=int((deltas < 0).sum()),
        delta=float(point.mean()),
        lower=float(lower),
        upper=float(upper),
    )


def pool(values):
    trained = values["adapted"]
    n = len(trained)
    assert n and [r["rank"] for r in trained] == [
        r["rank"] for r in values["untouched"]
    ]
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(DRAWS, n))
    summary = {
        a: dict(all=totals(rows), **{k: totals(rows, [k]) for k in KEYS})
        for a, rows in values.items()
    }
    gaps = {
        view: compare(values, draws, ("adapted", view), ("untouched", view))
        for view in ledger.VIEWS
    }
    for name, a, b in (
        ("labels", "clear", "blind"),
        ("move", "rotate", "clear"),
        ("lookup", "actual", "clear"),
    ):
        gaps[name] = compare(values, draws, ("adapted", a), ("adapted", b))
    full = summary["adapted"]["all"]
    binding = (
        n >= 64
        and gaps["labels"]["lower"] > 0
        and all(full[k]["paired"] >= n for k in ("clear", "rotate"))
    )
    return dict(
        families=n,
        counts=summary,
        gaps=gaps,
        gain=n >= 64 and gaps["actual"]["lower"] > 0,
        binding=binding,
    )


def grade(pin):
    clock = c.start()
    if SCORE.exists():
        raise FileExistsError(SCORE)
    rec = c.read(capture.SEAL, pin)
    files, spec, source, runs = capture.open_both(rec["fit"], rec["releases"])
    assert (
        rec["bindings"] == files
        and rec["requests"] == spec["requests"]
        and rec["groups"] == len(source)
    )
    check = c.read(d.E / "requests.json", rec["requests"])
    goals = list(
        c.consume(d.SOURCE / "references.jsonl.gz", check["files"]["references"])
    )
    with v.library() as book:
        for ask, key in zip(source, goals, strict=True):
            verify_key(book, ask, key)
    values = {
        arm: [
            results(key, row["turns"]) for key, row in zip(goals, entries, strict=True)
        ]
        for arm, entries in runs.items()
    }
    pools = {
        p: pool({a: [r for r in rows if r["pool"] == p] for a, rows in values.items()})
        for p in ("sign", "word")
    }
    categories = {
        k: {
            a: totals([r for r in rows if r["kind"] == k]) for a, rows in values.items()
        }
        for k in sorted(d.KINDS)
    }
    case_hash = c.rows(
        d.W / "scores.jsonl.gz",
        (dict(arm=a, **r) for a, rows in values.items() for r in rows),
    )
    result = dict(
        freeze=pin,
        bindings={**files, **c.pins((d.R / "grade.py",)), str(capture.SEAL): pin},
        rows=case_hash,
        draws=DRAWS,
        seed=SEED,
        pools=pools,
        subsets=categories,
        better=all(p["gain"] for p in pools.values()),
        useful=all(p["binding"] for p in pools.values()),
        cost=c.cost(clock),
    )
    print(
        "score", c.save(SCORE, result), result["better"], result["useful"], flush=True
    )
    for p, z in pools.items():
        print(
            p,
            {
                a: {k: v["all"][k]["paired"] for k in ledger.VIEWS}
                for a, v in z["counts"].items()
            },
            z["gaps"]["actual"],
            z["gaps"]["labels"],
        )


if __name__ == "__main__":
    grade(*sys.argv[1:])
