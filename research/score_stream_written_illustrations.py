"""Match complete illustrated replies on all layouts against the published native route."""

from __future__ import annotations
from collections import Counter, defaultdict
from time import perf_counter
import sys

from research import read_stream_written_answers as reader
from research import score_stream_written_answers as exams
from research import stream_written_cases as plan
from research import grade_stream_dialogue as former
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

RESULT = plan.PUBLIC / "illustrated-results.json"
LEDGER = plan.PUBLIC / "illustrated-grades.jsonl.gz"
EARLIER = "8e0a5eabae1462b6dd7fc960963c36027f55f14f0758ad153476f1cc9ee6efc5"
LAYOUTS = plan.books.LAYOUTS
LOOKUP = "compact"
CODE = (
    "research/score_stream_written_illustrations.py",
    "research/score_stream_written_answers.py",
    "research/grade_stream_dialogue.py",
    "research/read_stream_written_answers.py",
)


def previous():
    if not __debug__ or sha(former.RESULT) != EARLIER:
        raise ValueError("Need signed benchmark")
    old = read(former.RESULT)
    if any(sha(k) != v for k, v in old["bindings"].items()):
        raise ValueError("Old scorer changed")
    earlier = {}
    for row in load_rows(former.PRIVATE / "articles.jsonl.gz", old["ledgers"]["grades"]):
        if row["arm"] == "native" and row["layout"] in LAYOUTS + (LOOKUP,):
            k = (row["example"], row["layout"])
            if k in earlier:
                raise ValueError("Repeated published response")
            earlier[k] = row
    assert len(earlier) == 4096
    for layout in LAYOUTS + (LOOKUP,):
        for key, value in old["articles"]["native"][layout].items():
            score = sum(bool(earlier[i, layout]["grade"][key]) for i in range(1024))
            assert score == value["replies"]["right"]
    return earlier


def visit_info(v):
    status = v["status"]
    key = v["fields"][0] if v.get("fields") else None
    if status == "found":
        if not key or not v["record"] or not v["source"]:
            raise ValueError("Missing shelf evidence")
        record = v["record"]
    elif status in {"absent", "no_request", "unreadable", "too_long"}:
        record = None
    else:
        raise ValueError("Unexpected consultation")
    return dict(key=key, record=record)


def joined(earlier, queries, labels, illustrated, search):
    for i, q in enumerate(queries):
        assert i == q["index"] * 4 + q["language"] * 2 + q["reverse"]
        label = labels[q["index"]]
        for layout in LAYOUTS + (LOOKUP,):
            old = earlier[(i, layout)]
            assert old["record"] == label[0]["record"]
            assert all(q[k] == old[k] for k in ("language", "index", "form", "reverse"))
            if layout == LOOKUP:
                x = search.pop(str(i))
                v = visit_info(x["visit"])
                assert (v["record"] is not None) == (x["request"] is not None)
            else:
                x = illustrated.pop(f"{i}/{layout}")
                v = None
                assert x["visit"] is None and x["request"] is None
            a = x["answer"]
            flags = former.score("native", "intact" if v else layout, q, label, a, v)
            assert set(flags) == set(old["grade"])
            if v and not v["record"]:
                assert not flags["main"] and not flags["entry"]
            yield dict(
                example=i,
                index=q["index"],
                reverse=q["reverse"],
                language=former.LANGUAGES[q["language"]],
                layout=layout,
                status=x["visit"]["status"] if v is not None else "given",
                stop=a["stop"],
                hash=a["hash"],
                low=a["low"],
                prior=old["grade"],
                writer=flags,
            )
    if search or illustrated:
        raise ValueError("Extra examples")


def summarize(rows, layout):
    keys = list(rows[0]["writer"])
    counts = {}
    pairs = {}
    for tag in ("prior", "writer"):
        counts[tag] = {k: sum(int(r[tag][k]) for r in rows) for k in keys}
        by = defaultdict(list)
        for r in rows:
            by[r["index"]].append(bool(r[tag]["main"]))
        counts[tag]["whole_families"] = sum(all(g) for g in by.values())
    for metric in ("main", "pictures", "grounded", "tone", "name", "literal", "full_statement"):
        pairs[metric] = exams.interval(
            [r["index"] for r in rows],
            [r["writer"][metric] for r in rows],
            [r["prior"][metric] for r in rows],
        )
    out = dict(
        n=len(rows),
        counts=counts,
        paired=pairs,
        stops=dict(Counter(r["stop"] for r in rows)),
        visits=dict(Counter(r["status"] for r in rows)),
    )
    if layout == LOOKUP:
        out["unaided"] = dict(
            Counter(
                "correct" if r["writer"]["literal"] else "other" for r in rows if r["status"] != "found"
            )
        )
    return out


def compare(ledger):
    by = defaultdict(dict)
    for r in ledger:
        if r["layout"] in by[r["example"]]:
            raise ValueError("Duplicate layout")
        by[r["example"]][r["layout"]] = r
    if not by or any(set(x) != set(LAYOUTS + (LOOKUP,)) for x in by.values()):
        raise ValueError("Ordinary and intervened layouts needed")
    groups = {}
    for lang in (*former.LANGUAGES, "both"):
        cases = [v for v in by.values() if lang == "both" or v["intact"]["language"] == lang]
        report = {
            layout: summarize([v[layout] for v in cases], layout) for layout in LAYOUTS + (LOOKUP,)
        }
        together = {}
        for tag in ("prior", "writer"):
            scores = [int(all(v[k][tag]["main"] for k in LAYOUTS)) for v in cases]
            together[tag] = scores
        joint = exams.interval(
            [v["intact"]["index"] for v in cases], together["writer"], together["prior"]
        )
        report["every_layout"] = dict(
            n=len(cases), paired=joint, prior=sum(together["prior"]), writer=sum(together["writer"])
        )
        groups[lang] = report

    def delta(lang, layout):
        return groups[lang][layout]["paired"]["main"]

    checks = dict(
        improve_en=delta("en", "intact")["delta"] > 0,
        improve_zh=delta("zh", "intact")["delta"] > 0,
        pooled=delta("both", "intact")["interval"][0] > 0,
        reverse=delta("both", "reverse")["delta"] >= 0,
        substitute=delta("both", "substitute")["delta"] >= 0,
        retrieval=delta("both", LOOKUP)["delta"] >= 0,
    )
    return groups, checks


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    interpreted, registry = reader.authenticated(pin)

    def answers(name):
        return {r["uid"]: r for r in reader.responses(name, interpreted, registry)}

    illustrated, search = answers("illustrated"), answers("search")
    assert len(illustrated) == 3072 and len(search) == 1024
    _, queries, _ = plan.books.projections(plan.transfer.SHEETS)
    ledger = list(joined(previous(), queries, former.sources(), illustrated, search))
    assert len(ledger) == 4096
    summary, checks = compare(ledger)
    result = dict(
        interpreter=pin,
        controls=interpreted["bindings"]["controls"],
        earlier=EARLIER,
        code={k: sha(k) for k in CODE},
        seed=exams.SEED,
        draws=exams.TRIALS,
        scores=summary,
        tests=checks,
        passed=all(checks.values()),
        ledger=save_rows(LEDGER, ledger),
        cost=receipt(root, start),
    )
    assert result["cost"]["seconds"] < 5400 and result["cost"]["swap_bytes"] == 0
    write(RESULT, result)
    print("Illustrated", sha(RESULT), checks, result["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
