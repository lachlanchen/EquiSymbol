"""Re-score frozen free pictures with a common reader and cluster controls."""

from collections import defaultdict
from time import perf_counter
import sys

from research import compare_stream_replies as base, read_stream_whole_ink as current
from research import check_stream_translation_drift as drift
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

exam = base.exam
art = base.art
plan = base.plan
BASELINE = base.BASELINE
ASSISTANT = base.ASSISTANT
ROOT = current.raw.pen.DOC
TARGET = ROOT / "result.json"
PATH = current.raw.pen.LOCAL / "assessment.jsonl.gz"
PLAN = current.raw.pen.ink.PLAN
SEED = 8123241
CANDIDATES = ("whole", "whole/unique")
REFERENCES = (BASELINE, "tied/teacher", "tied", ASSISTANT)
CHECK = ("full", "tied/teacher")
SOURCE = (
    "research/score_stream_whole_ink.py",
    "research/check_stream_translation_drift.py",
    "research/read_stream_whole_ink.py",
    "research/compare_stream_replies.py",
    "tests/test_score_whole_ink.py",
)


def accepted(control, pin):
    path = base.result("reciprocal")
    if not __debug__ or sha(path) != control or sha(ROOT / "design.md") != PLAN:
        raise ValueError("Require both terminal studies")
    record = read(path)
    streams, bind = base.authenticated("reciprocal", record["bindings"]["pins"])
    assert bind == record["bindings"] and record["ledger"] == sha(base.ledger("reciprocal"))
    original = load_rows(base.ledger("reciprocal"), record["ledger"])
    release, registry = current.authenticated("whole", pin)
    assert len(registry) == len(plan.SUITES)
    audit = read(ROOT / "fit-audit.json")
    state = read(ROOT / "fit.json")
    assert state["control"] == read(current.raw.pen.previous.DOC / "tied" / "fit-audit.json")["fit"]
    assert audit["fit"] == sha(ROOT / "fit.json") and release["model"] == state["selected"]["weights"]
    assert state["control"] == sha(current.raw.pen.previous.DOC / "tied" / "fit.json")
    assert audit["source"] == sha("research/audit_stream_whole_ink.py")

    def joined(suite):
        a = current.responses(suite, release, registry, "teacher")
        b = current.responses(suite, release, registry, "unique")
        for old, p, q in zip(streams(suite), a, b, strict=True):
            assert old[BASELINE]["uid"] == p["uid"] == q["uid"]
            assert p["answer"]["hash"] == q["answer"]["hash"]
            assert p["visit"] == q["visit"]
            yield {
                BASELINE: old[BASELINE],
                "tied": old["tied"],
                "tied/teacher": old["tied/teacher"],
                "whole": p,
                "whole/unique": q,
            }

    return (
        joined,
        original,
        release,
        registry,
        dict(
            plan=PLAN,
            comparison=control,
            readout=pin,
            fit=audit["fit"],
            audit=sha(ROOT / "fit-audit.json"),
            code={k: sha(k) for k in SOURCE},
        ),
    )


def paired(rows, arm, metric):
    return [row["grades"][arm][metric] for row in rows]


def comparisons(arms):
    if not set(CANDIDATES + CHECK + ("tied",)) <= set(arms):
        raise ValueError("Comparison arms missing")
    return [(x, y) for x in CANDIDATES for y in REFERENCES if y in arms] + [("whole/unique", "whole")]


def summarize(rows):
    task = rows[0]["task"]
    arms = tuple(rows[0]["grades"])
    fields = tuple(rows[0]["grades"][BASELINE])
    if not all(
        set(t["grades"]) == set(arms) and all(set(g) == set(fields) for g in t["grades"].values())
        for t in rows
    ):
        raise ValueError("Unequal grade fields")
    keys = [q["unit"] for q in rows]
    data = {}
    totals = {}
    for name in arms:
        report, raw = exam.aggregate(rows, name)
        if task in ("fields", "marks"):
            blocks = exam.paired(rows)
            raw["both"] = [
                int(all(v["grades"][name]["exact"] for v in pair.values())) for pair in blocks.values()
            ]
            report["both"] = sum(raw["both"])
        totals[name] = report
        data[name] = raw
    kept = (
        ("main", "name", "tone", "entry", "pictures")
        if task == "articles"
        else ("exact", "f1", "both", "chrf", "ended_chrf")
    )
    windows = {}
    for x, y in comparisons(arms):
        out = windows[x + "-" + y] = {}
        for k in kept:
            if k not in data[x]:
                continue
            units = list(dict.fromkeys(keys)) if k == "both" else keys
            out[k] = exam.interval(units, data[x][k], data[y][k], seed=SEED)
    return dict(n=len(rows), units=len(set(keys)), scores=totals, changes=windows)


def across(rows, metric, *, unit):
    raw = [list(g.values()) for g in rows.values()]
    if any(len(v) != len(raw[0]) for v in raw):
        raise ValueError("Layouts missing")
    names = tuple(raw[0][0]["grades"])
    scores = {k: [int(all(q["grades"][k][metric] for q in v)) for v in raw] for k in names}
    keys = [v[0][unit] for v in raw]
    return dict(
        n=len(keys),
        units=len(set(keys)),
        counts={k: sum(v) for k, v in scores.items()},
        changes={
            x + "-" + y: exam.interval(keys, scores[x], scores[y], seed=SEED)
            for x, y in comparisons(names)
        },
    )


def table(ledger):
    groups = defaultdict(lambda: defaultdict(list))
    for r in ledger:
        groups[r["task"]][r["tag"]].append(r)
    if "articles" in groups:
        articles = groups["articles"]
        for view in art.LAYOUTS + (art.LOOKUP,):
            if "en/" + view in articles:
                articles["all/" + view] = sorted(
                    articles["en/" + view] + articles["zh/" + view], key=lambda v: v["id"]
                )
                assert len(articles["all/" + view]) == 1024
    out = {}
    for task, parts in groups.items():
        sections = out[task] = {}
        for label, rows in parts.items():
            section = sections[label] = summarize(rows)
            if label.endswith("/intact") and task != "articles":
                other = parts[label.removesuffix("intact") + "exchanged"]
                assert [(x["unit"], x["side"]) for x in rows] == [(x["unit"], x["side"]) for x in other]
                section["exchange"] = {
                    k: exam.interval(
                        [r["unit"] for r in rows],
                        [r["grades"][k]["exact"] for r in rows],
                        [r["grades"][k]["exact"] for r in other],
                        seed=SEED,
                    )
                    for k in section["scores"]
                }
    if "illustrated" in plan.SUITES:
        for lang in ("en", "zh", "all"):
            cases = defaultdict(dict)
            for layout in art.LAYOUTS:
                for r in groups["articles"][lang + "/" + layout]:
                    assert layout not in cases[r["id"]]
                    cases[r["id"]][layout] = r
            assert all(set(r) == set(art.LAYOUTS) for r in cases.values())
            out["articles"][lang + "/joint"] = across(cases, "main", unit="unit")
    if "transfer" in plan.SUITES:
        mark = groups["marks"]
        for tag in {s.rsplit("/", 2)[0] for s in mark}:
            for blank in (0, 1):
                bundles = defaultdict(dict)
                for mode in ("pictures", "exchange"):
                    for r in mark[f"{tag}/{mode}/{blank}"]:
                        k = (r["side"], mode)
                        assert k not in bundles[r["unit"]]
                        bundles[r["unit"]][k] = r
                assert all(len(t) == 4 for t in bundles.values())
                out["marks"][tag + "/both/" + str(blank)] = across(bundles, "exact", unit="unit")
    return out


def translation(rows, name):
    subset = [r for r in rows if r["task"] == "translate"]
    result = {}
    for label in ("en", "zh", "all"):
        group = [r for r in subset if label == "all" or r["tag"].startswith(label + "/")]
        # Preserve any within-corpus clustering, even across directions.
        units = [(r["tag"].split("/")[1], r["unit"]) for r in group]
        if not group:
            raise ValueError("Missing translation direction")

        def ended(mark):
            return mark["eos"] and mark["valid"]

        for row in group:
            for key in (name, *REFERENCES):
                g = row["grades"][key]
                assert g["ended_chrf"] == g["chrf"] * int(ended(g))
        scores = {a: paired(group, a, "ended_chrf") for a in (name, *REFERENCES)}
        wrong = [m["wrong"] * int(ended(m)) for m in (x["grades"][name] for x in group)]
        result[label] = dict(
            n=len(group),
            valid_end=sum(int(ended(x["grades"][name])) for x in group),
            means={k: sum(v) / len(v) for k, v in scores.items()},
            exchanged=sum(wrong) / len(wrong),
            paired={
                k: exam.interval(units, scores[name], v, seed=SEED)
                for k, v in {**{a: scores[a] for a in REFERENCES}, "exchanged": wrong}.items()
            },
        )
    return result


def criteria(trans, tables, name):
    checks = {"ending": 10 * trans["all"]["valid_end"] >= 9 * trans["all"]["n"]}
    for lang in ("en", "zh"):
        for arm in (*CHECK, "exchanged"):
            checks[lang + "/translation/" + arm] = trans[lang]["paired"][arm]["interval"][0] > 0
        for task, tag in [
            ("mlqa", lang + "/intact"),
            ("xquad", lang),
            ("numbers", lang),
            ("mgsm", lang),
            ("articles", lang + "/intact"),
        ]:
            metric = "main" if task == "articles" else "exact"
            r = tables[task][tag]["changes"][name + "-tied/teacher"][metric]
            checks[lang + "/" + task] = r["interval"][0] > -0.03
    return dict(checks=checks, pass_all=all(checks.values()))


def history(release, registry):
    ids = {p["id"]: p for p in plan.exam_rows() if p["task"] == "translate"}
    source = plan.Sources()
    raw = current.raw.saved("whole", "exam", registry)
    lines = [current.responses("exam", release, registry, x) for x in current.READERS]
    reports = defaultdict(list)
    low = drawn = unknown = 0
    for item, first, exact in zip(raw, *lines, strict=True):
        uid = first["uid"]
        assert item["uid"] == uid == exact["uid"]
        if uid not in ids:
            continue
        q = plan.page_for(uid, 192, source.paper(ids.pop(uid)["text"]))
        reply = drift.release.recover(q, item["call"])
        assert reply is not None and item["continuation"] is None
        a, b = first["answer"], exact["answer"]
        assert reply.cells.fingerprint == a["hash"] == b["hash"] and a["stop"] == reply.stop
        assert len(a["raw"]) == len(b["raw"]) == len(reply.cells)
        low += a["low"]
        drawn += a["emissions"]
        unknown += b["low"]
        reports["optical"].append(drift.runs(a["raw"]))
        reports["exact"].append(drift.runs(b["raw"]))
        reports["physical"].append(
            drift.runs(tuple((g.width, g.height, g.rgba) for g in reply.cells.cells))
        )
    assert not ids and len(reports["physical"]) == 256
    return dict(
        drawn=drawn,
        uncertain=low,
        unidentified=unknown,
        groups={k: drift.report(v) for k, v in reports.items()},
    )


def main(control, pin):
    if TARGET.exists() or PATH.exists():
        raise FileExistsError("Preserve earlier grades")
    t = perf_counter()
    root = cpu()
    streams, before, release, registry, bind = accepted(control, pin)
    rows = list(base.usual(streams, True))
    rows.extend(base.materials(streams, True, True))
    rows.extend(base.transfer(streams))
    assert len(rows) == sum(map(len, registry.values())) == 15280
    for a, b in zip(rows, before, strict=True):
        assert {k: v for k, v in a.items() if k != "grades"} == {
            k: v for k, v in b.items() if k != "grades"
        }
        for k, v in a["grades"].items():
            if k not in CANDIDATES:
                assert v == b["grades"][k]
    print("All original control scores reproduced", flush=True)
    tables = table(rows)
    contrasts = {name: translation(rows, name) for name in CANDIDATES}
    decisions = {k: criteria(x, tables, k) for k, x in contrasts.items()}
    recurrence = history(release, registry)
    assert accepted(control, pin)[-1] == bind
    record = save_rows(PATH, rows)
    cost = receipt(root, t)
    assert cost["seconds"] <= 5400 and cost["swap_bytes"] == 0
    write(
        TARGET,
        dict(
            bindings=bind,
            rows=len(rows),
            ledger=record,
            tables=tables,
            translation=contrasts,
            repetitions=recurrence,
            decisions=decisions,
            primary="whole",
            draws=exam.TRIALS,
            seed=SEED,
            cost=cost,
        ),
    )
    print(sha(TARGET), decisions["whole"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
