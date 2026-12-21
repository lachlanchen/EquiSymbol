"""Join references only after global picture, logit, book and archive verification."""

import sys
import numpy as np
from equisymbol.visual_dialogue import ink, volume
from research.script_history import pages
from . import study as s, audit, emit
from .study import c

PRIOR = c.BASE / "reading-intention"
OLD = c.HOME / "reading-intention/checked.jsonl.gz"
KEYS = s.W / "graded.jsonl.gz"
COHORTS = ("previous", "transfer")
LEVELS = ("name", "direction", "page", "bag", "exact")
CODES = tuple(f"{k}_{v}" for k in s.METHODS for v in s.VIEWS)
TARGET = "both_clear"
CONTROLS = ("greedy_clear", "crossed_clear", "pooled_clear", "both_blind")
METRICS = ("all", "en", "zh", "response")
DRAWS = 10000


def closure(verified):
    check = s.read("verified", verified)
    data = s.read("answers", check["bindings"][str(s.path("answers"))])
    meta = s.read("sources", check["bindings"][str(s.path("sources"))])
    if (
        check["signals"] != data["files"]
        or not check["exact_equal"]
        or not check["total"] == data["total"] == meta["total"]
    ):
        raise ValueError("Missing paired closure")
    if (
        data["bindings"][str(s.path("sources"))]
        != check["bindings"][str(s.path("sources"))]
    ):
        raise ValueError("Incorrect reference basis")
    output, _, _ = audit.archive_paths(data)
    cases, _ = s.inputs(meta)
    out = list(c.consume(output, data["files"][emit.FILES[0]]))
    if len(cases) != len(out) or not all(
        all(r[k] == v for k, v in case.items())
        for case, r in zip(cases, out, strict=True)
    ):
        raise ValueError("Address change")
    return meta, data, out


def reference(row, book):
    page = book.lookup(row["title"])
    table, _ = volume.table(book, page)
    assert page.head == row["title"] and page.group == row["family"]
    assert [q.ink.digest for q in table.rows] == row["rows"]
    assert ink.visual_hash(table.render()[0]) == row["captioned"]
    order = pages.positions(table)
    assert len(order) >= 3
    return [row["rows"][i - 1] for i in order]


def previous():
    old = c.read(PRIOR / "result.json", s.SCORED)
    grades = {}
    for r in c.consume(OLD, old["ledger"]):
        if r["group"] == "fresh":
            k = (r["rank"], r["lang"], r["reverse"])
            assert k not in grades
            grades[k] = r
    assert len(grades) == 512
    return grades, old["positive"]["fresh"]["readers"]["photo"]["operations"][
        "explicit"
    ]["clear"]


def grade(ref, row, target, old):
    if ref["reverse"]:
        target = list(reversed(target))
    metrics = {}
    for name in s.METHODS:
        selector, flag = s.orientation(name)
        answer = row["arms"][name]
        title = row["titles"][selector]["name"]
        flag_value = row["direction"][flag]
        assert (selector, flag_value) == (answer["selector"], answer["reverse"])
        for view in s.VIEWS:
            seq = answer["outputs"].get(view)
            visible = seq is not None and seq["stop"] == "stop"
            right = title == ref["title"]
            opened = right and answer["status"] == "opened"
            if opened and view == "clear":
                assert seq["sheet"] == ref["captioned"]
            metrics[name + "_" + view] = dict(
                name=right,
                direction=flag_value == ref["reverse"],
                page=opened,
                bag=bool(opened and visible and sorted(seq["marks"]) == sorted(target)),
                exact=bool(opened and visible and seq["marks"] == target),
            )
    if ref["cohort"] == "previous":
        comparator = old.pop((ref["rank"], ref["language"], ref["reverse"]))
        assert comparator["tag"] == ref["form"]
        response = comparator["answers"]["photo"]
        explicit = response["scores"]["explicit"]["clear"]
        metrics["earlier"] = dict(
            name=response["title"],
            direction=response["direction"],
            page=response["title"] and response["opened"] == "opened",
            bag=explicit["unordered"],
            exact=explicit["good"],
        )
    choice = row["titles"]["pooled"]["decision"]
    legal = choice["name"] is not None
    certified = choice["certified"]
    coded = dict(
        covered=legal,
        certified=certified,
        stable=choice["stable"],
        coarse=choice["coarse"],
        right_if_certified=bool(certified and metrics[TARGET]["name"]),
        changed_name=choice["name"] != row["titles"]["greedy"]["name"],
        changed_direction=row["direction"]["single"] != row["direction"]["reverse"],
        tied_direction=row["direction"]["mean"] == 0,
        zero_first=row["direction"]["trials"][0]["difference"] == 0,
        different_trials=len({x["difference"] < 0 for x in row["direction"]["trials"]})
        > 1,
        at_limit=len(choice["visited"]) == 17,
    )
    return dict(
        id=ref["id"],
        cohort=ref["cohort"],
        ordinal=ref["ordinal"],
        form=ref["form"],
        language=ref["language"],
        reverse=ref["reverse"],
        goal=target,
        metrics=metrics,
        coded=coded,
    )


def join(meta, out):
    by_id = {row["id"]: row for row in out}
    references = list(c.consume(s.REFERENCE, meta["files"]["references.jsonl.gz"]))
    prior, check = previous()
    assert len(references) == len(out)
    records = []
    with volume.library() as book:
        for i in range(0, len(references), 4):
            block = references[i : i + 4]
            first = block[0]
            for k in (
                "family",
                "title",
                "rank",
                "ordinal",
                "form",
                "rows",
                "captioned",
                "cohort",
            ):
                assert all(q[k] == first[k] for q in block)
            assert [(q["language"], q["reverse"]) for q in block] == s.PRESENTATIONS
            target = reference(first, book)
            for ref in block:
                records.append(grade(ref, by_id.pop(ref["id"]), target, prior))
    assert not prior and not by_id
    return records, check


def array(records, codes, field):
    a = np.array(
        [[r["metrics"][k][field] for k in codes] for r in records], dtype=np.int8
    ).reshape(-1, 4, len(codes))
    return np.stack((a.min(1), a[:, :2].min(1), a[:, 2:].min(1), a.mean(1)), 2)


def paired(observation, tags):
    census = observation[:, None] if observation.ndim == 1 else observation
    # Each question form has equal weight in the second calculation.
    result = {}
    for name, values in (
        ("families", census),
        ("wording", np.stack([census[tags == f].mean(0) for f in np.unique(tags)])),
    ):
        n = len(values)
        take = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(DRAWS, n))
        # Evaluate one column at a time, keeping the same index vectors.
        intervals = np.stack(
            [
                np.quantile(values[:, i][take].mean(1), [0.025, 0.975])
                for i in range(values.shape[1])
            ]
        )
        result[name] = dict(
            n=n, mean=values.mean(0).tolist(), interval=intervals.tolist()
        )
    return result


def contrasts(a, codes, tags):
    answer = {}
    j = codes.index(TARGET)
    for opponent in CONTROLS + (("earlier",) if "earlier" in codes else ()):
        diff = a[:, j] - a[:, codes.index(opponent)]
        compare = paired(diff, tags)
        answer[opponent] = {
            label: dict(
                gains=int((diff[:, i] > 0).sum()),
                losses=int((diff[:, i] < 0).sum()),
                **{
                    name: dict(n=x["n"], mean=x["mean"][i], interval=x["interval"][i])
                    for name, x in compare.items()
                },
            )
            for i, label in enumerate(METRICS)
        }
    return answer


def report(records):
    n = len(records) // 4
    assert (
        n
        and len(records) == n * 4
        and all(
            r["ordinal"] == i // 4
            and (r["language"], r["reverse"]) == s.PRESENTATIONS[i % 4]
            for i, r in enumerate(records)
        )
    )
    codes = CODES + (("earlier",) if records[0]["cohort"] == "previous" else ())
    tags = np.array([r["form"] for r in records[::4]], dtype=int)
    stats = {k: {} for k in codes}
    for field in LEVELS:
        cube = array(records, codes, field)
        for j, k in enumerate(codes):
            all4, en, zh, singles = cube[:, j, :].sum(0)
            by_language = {}
            for language in ("en", "zh"):
                by_language[language] = [
                    sum(
                        row["metrics"][k][field]
                        for row in records
                        if row["language"] == language and row["reverse"] == reverse
                    )
                    for reverse in (False, True)
                ]
            stats[k][field] = dict(
                all=int(all4),
                en=int(en),
                zh=int(zh),
                response=int(4 * singles),
                sides=by_language,
            )
    contrasts0 = contrasts(cube, codes, tags)
    counts = {k: sum(x["coded"][k] for x in records) for k in records[0]["coded"]}
    return dict(
        families=n,
        questions=len(records),
        forms=len(set(tags)),
        names=counts,
        methods=stats,
        comparisons=contrasts0,
        passes={
            k: d["all"]["families"]["interval"][0] > 0 for k, d in contrasts0.items()
        },
    )


def selection(panels):
    old, new = panels["previous"], panels["transfer"]
    gates = dict(
        eligible=new["families"] >= 64,
        earlier=old["passes"]["earlier"],
        majority=2 * new["methods"][TARGET]["exact"]["all"] > new["families"],
        captions=new["passes"]["both_blind"],
    )
    return dict(
        gates=gates,
        recommend=all(gates.values()),
        pooling_advantage=gates["eligible"] and new["passes"]["crossed_clear"],
        direction_advantage=gates["eligible"] and new["passes"]["pooled_clear"],
    )


def profile(out):
    values = [x["clocks"] for x in out]

    def stats(a):
        return dict(
            total=float(np.sum(a)),
            median=float(np.median(a)),
            p95=float(np.quantile(a, 0.95)),
            max=float(np.max(a)),
        )

    return {k: stats([r[k] for r in values]) for k in values[0]}


def main(verified):
    t = s.begin("result")
    meta, data, out = closure(verified)
    records, check = join(meta, out)
    panels = {
        key: report([row for row in records if row["cohort"] == key]) for key in COHORTS
    }
    initial = panels["previous"]["methods"]["earlier"]["exact"]
    assert [initial[k] for k in ("all", "en", "zh", "response")] == [
        check["joint"],
        check["pairs"]["en"],
        check["pairs"]["zh"],
        check["questions"]["good"],
    ]
    assert all(
        panels[k]["questions"] == meta["panels"][k]["questions"] for k in COHORTS
    )
    assert data["total"] == sum(v["questions"] for v in panels.values())
    policy = selection(panels)
    pins = c.pins(
        [
            s.A / "protocol.md",
            s.R / "assess.py",
            s.path("sources"),
            s.path("answers"),
            s.path("verified"),
            PRIOR / "result.json",
            PRIOR / "routing.json",
            PRIOR / "freeze.json",
            PRIOR / "single.json",
            "research/script_history/pages.py",
        ]
    )
    timing = profile(out)
    digest = c.rows(KEYS, records)
    s.publish(
        "result", t, pins, panels=panels, ledger=digest, decision=policy, profile=timing
    )
    for k, report0 in panels.items():
        print(k, report0["methods"][TARGET]["exact"])
    print(policy)


if __name__ == "__main__":
    main(*sys.argv[1:])
