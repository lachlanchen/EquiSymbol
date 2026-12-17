"""Recompute each registered score from item ledgers before a deployment decision."""

from time import perf_counter
import sys
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from . import capture as c, reading, translation as tr, retention, news
from .capture import NEW, NEWS, REPEAT, e, src

PUBLIC = e.PUBLIC / "decision.json"
BASELINE = 2_127_532_032


def quality(news_panel, legacy, qa, skill, eligible):
    mandatory = {"translations", "additional", "fresh", REPEAT}
    if set(legacy) != mandatory:
        raise ValueError("Four earlier panels required")
    tests = dict(
        qualified=eligible,
        reading=qa["passes"],
        news=news_panel["gain"],
        retention=skill["folded"]["passes"],
        **{task: d["retains"] for task, d in legacy.items()},
    )
    better = all(tests.values())
    preservation = dict(
        new_comparison=better,
        news=news_panel["preservation"],
        retention=skill["shared"]["passes"],
        **{task: legacy[task]["preservation"] for task in ("translations", "additional", REPEAT)},
    )
    assert all(isinstance(a, bool) for a in (*tests.values(), *preservation.values()))
    return dict(
        improvement=tests,
        passes=better,
        larger_writer=preservation,
        quality_for_replacement=all(preservation.values()),
        independent_deployment_verified=False,
        deployment_changed=False,
    )


def recount_translation(task, digest, pin, qualified, expected):
    report = c.earlier.report(tr.RESULT / (task + ".json"), digest, tr.__file__)
    assert report["freeze"] == pin and report["task"] == task
    rows = list(load_rows(tr.PRIVATE / (task + ".jsonl.gz"), report["ledger"]))
    assert len(rows) == report["n"] == expected == len({x["id"] for x in rows})
    stats = tr.estimates(task, rows)
    assert all(report[k] == v for k, v in stats.items())
    decision = tr.assess(task, stats, qualified)
    assert report["decision"] == decision
    return decision


def recount_reading(digest, pin):
    report = c.earlier.report(reading.PUBLIC, digest, reading.__file__)
    assert report["freeze"] == pin and report["previous"] == sha(reading.prior.PUBLIC)
    rows = list(load_rows(reading.LEDGER, report["ledger"]))
    assert report["documents"] == len(rows) == len({r["id"] for r in rows}) == 512
    assert report["new_records"] == 4096
    assert report["all"] == reading.summarize(rows)
    assert report["without_pretraining_matches"] == reading.summarize(
        [r for r in rows if not r["overlap"]]
    )
    decision = reading.judge(report["all"])
    assert report["decision"] == decision
    return decision


def recount_retention(digest, pin, b):
    d = c.earlier.report(retention.PUBLIC, digest, retention.__file__)
    assert d["freeze"] == pin and d["previous"] == sha(retention.prior_arms.PUBLIC)
    assert d["original_code"] == {k: sha(k) for k in retention.past.CODE}
    items, small, large, tests = retention.controls(b)
    items[NEW] = retention.load(d)
    full = retention.aggregate(items, small, large)
    assert d["statistics"] == full and d["required"] == tests
    decision = retention.judge(full, tests)
    assert decision == d["decision"]
    return decision


def main(pin, primary, earlier, fresh, original, additional, answers, retained):
    start = perf_counter()
    root = src.bounds(8, False)
    if PUBLIC.exists():
        raise FileExistsError("Preserve original decision")
    b, cards = c.closed(pin)
    count = c.coverage(cards, b)
    assert count == read(c.FREEZE)["count"]
    registration = news.verify(b["news"])
    n = c.earlier.report(c.earlier.RESULT, b["earlier"], c.earlier.__file__)["qualification"]
    news_test = recount_translation(NEWS, primary, pin, registration["qualified"], registration["count"])
    proofs = dict(wmt19=earlier, fresh=fresh, translations=original, additional=additional)
    numbers = dict(
        wmt19=c.first.news.verify(news.PREVIOUS)["count"],
        fresh=n * 2,
        translations=512 * 4,
        additional=112 * 4,
    )
    translations = {k: recount_translation(k, h, pin, True, numbers[k]) for k, h in proofs.items()}
    qa = recount_reading(answers, pin)
    skill = recount_retention(retained, pin, b)
    decision = quality(news_test, translations, qa, skill, n >= 224)
    params = cards[NEW]["inventory"]
    assert params["total"] == 21_132_480 and params["writer_weights"] == b["weights"]
    assert params["projection_source"] == b["reader"] and params["locked"]
    costs = {}
    for name, card in cards.items():
        costs[name] = dict(
            model=card["model"],
            load=card["load"],
            tasks={
                task: dict(
                    n=sum(u["n"] for u in v["outputs"].values()),
                    joules=v["joules"],
                    seconds=v["seconds"],
                )
                for task, v in card["tasks"].items()
            },
            joules=card["joules"],
            resources=card["cost"],
        )
    assert all(v["tasks"][NEWS]["n"] == registration["count"] for v in costs.values())
    cost = src.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        PUBLIC,
        dict(
            protocol=e.PROTOCOL,
            correction=e.CORRECTION,
            trial=b["trial"],
            fit=b["tied"],
            freeze=pin,
            previous=b["decision"],
            news=b["news"],
            assessments=dict(wmt20=primary, answers=answers, retention=retained, **proofs),
            responses=count,
            news_verdict=news_test,
            earlier_panels=translations,
            answers=qa,
            skills=skill,
            inventory=params,
            comparison=BASELINE,
            weight_ratio=BASELINE / params["total"],
            decision=decision,
            run_costs=costs,
            cost=cost,
            code=sha(__file__),
        ),
    )
    print("terminal", sha(PUBLIC), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
