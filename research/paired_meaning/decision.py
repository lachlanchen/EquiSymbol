"""Separate prediction effects, larger-model retention and production eligibility."""

from time import perf_counter
import sys

from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.tied_writing.decision import BASELINE
from . import capture as c, translation as tr, reading, retention, news

PREVIOUS = (tr.past.NEWS, tr.past.REPEAT, c.past.FRESH, "translations", "additional")
OUT = c.data.HERE / "decision.json"


def verdict(primary, earlier, qa, auxiliary):
    if (
        set(earlier) != set(PREVIOUS)
        or set(qa) != set(c.NEW)
        or set(auxiliary) != set(c.NEW)
    ):
        raise ValueError("Incomplete transfer evidence")
    results = {}
    for a in c.NEW:
        first = primary["arms"][a]
        requirements = dict(
            screened=primary["qualified"],
            parent_gain=first["tied"]["gain"],
            shared_news=first["shared"]["retention"],
            reading=qa[a]["passes"],
            parent_skills=auxiliary[a]["tied"]["passes"],
            shared_skills=auxiliary[a]["shared"]["passes"],
        )
        unavailable = []
        for task in PREVIOUS:
            block = earlier[task]["arms"][a]
            requirements[task + "_parent"] = block["tied"]["retention"]
            if task != c.past.FRESH:
                requirements[task + "_shared"] = block["shared"]["retention"]
            else:
                assert "shared" not in block
                unavailable.append("fresh_shared")
        assert all(isinstance(v, bool) for v in requirements.values())
        results[a] = dict(
            conditions=requirements,
            unavailable=unavailable,
            misses=[k for k, v in requirements.items() if not v],
            passes=all(requirements.values()),
        )
    return dict(
        signed_order=primary["signed_order"],
        content=primary["content"],
        candidates=results,
        production_replay=False,
        default_changed=False,
    )


def translations(task, pin, digest, number):
    doc = c.original.earlier.report(tr.PUBLIC / (task + ".json"), digest, tr.__file__)
    assert (
        doc["freeze"] == pin
        and doc["task"] == task
        and doc["dependencies"] == tr.scripts()
    )
    examples = list(load_rows(tr.PRIVATE / (task + ".jsonl.gz"), doc["ledger"]))
    assert len(examples) == doc["n"] == number
    recovered = tr.estimates(task, examples)
    assert all(v == doc[k] for k, v in recovered.items())
    tests = tr.assess(task, recovered, True)
    assert tests == doc["decision"]
    return tests


def questions(b, pin, digest):
    doc = c.original.earlier.report(reading.PUBLIC, digest, reading.__file__)
    assert doc["freeze"] == pin and doc["previous"] == sha(reading.prior.PUBLIC)
    examples = list(load_rows(reading.LEDGER, doc["ledger"]))
    assert (
        len(examples) == doc["documents"] == 512
        and doc["new_records"] == 3 * c.free.COUNT
    )
    recount = reading.audit(examples, reading.previous(b))
    assert all(v == doc[k] for k, v in recount.items())
    return recount["decision"]


def skills(b, pin, digest):
    doc = c.original.earlier.report(retention.PUBLIC, digest, retention.__file__)
    assert doc["freeze"] == pin and doc["previous"] == sha(retention.prior.PUBLIC)
    assert doc["original_code"] == retention.sources()
    recount = retention.recount(b, doc["records"])
    assert all(v == doc[k] for k, v in recount.items())
    return recount["decision"]


def summary(cards, b):
    comparison = {}
    for k, card in cards.items():
        cost = dict(
            model=card["model"],
            load_seconds=card["load"],
            resources=card["cost"],
            board_joules=card["joules"],
            tasks={
                t: dict(
                    seconds=d["seconds"],
                    n=sum(v["n"] for v in d["outputs"].values()),
                    joules=d["joules"],
                )
                for t, d in card["tasks"].items()
            },
        )
        if k in c.NEW:
            assert card["inventory"]["total"] <= BASELINE // 100
            report = read(c.train.release(k))
            runs = report["sessions"]
            joules = [v["board_joules"] for v in runs]
            cost["learning"] = dict(
                writer=report["variant"]["parameters"],
                predictor=read(c.train.TRIAL)["runs"][0]["initial"][
                    "predictor_parameters"
                ],
                seconds=sum(v["cost"]["wall_seconds"] for v in runs),
                board_joules=sum(joules) if None not in joules else None,
                steps=report["steps"],
                instructions=report["totals"]["requests"],
                actions=report["totals"]["active"],
                compared=report["totals"]["compared"],
            )
        comparison[k] = cost
    for k in ("steps", "instructions", "actions", "compared"):
        assert len({comparison[a]["learning"][k] for a in c.NEW}) == 1
    assert all(comparison[k]["model"] == v for k, v in b["models"].items())
    return comparison


def main(pin, primary, *scores):
    start = perf_counter()
    root = c.src.bounds(8, False)
    if OUT.exists():
        raise FileExistsError("Keep original decision")
    b, cards = c.closed(pin)
    outputs = c.coverage(b, cards)
    assert outputs == read(c.FREEZE)["count"]
    registered = news.verify(b["news"])
    assert registered["qualified"]
    before = read(c.e.BASE_DECISION)
    n = {t: read(tr.past.RESULT / (t + ".json"))["n"] for t in PREVIOUS}
    assert all(
        sha(tr.past.RESULT / (t + ".json")) == before["assessments"][t]
        for t in PREVIOUS
    )
    assert all(
        card["tasks"][c.TASK]["outputs"][c.TASK]["n"] == registered["count"]
        for card in cards.values()
    )
    assert all(
        cards[a]["tasks"][t]["outputs"][t]["n"] == n[t] for t in PREVIOUS for a in c.NEW
    )
    manifests = dict(zip((*PREVIOUS, "reading", "retention"), scores, strict=True))
    first = translations(c.TASK, pin, primary, registered["count"])
    other = {t: translations(t, pin, manifests[t], n[t]) for t in PREVIOUS}
    qa = questions(b, pin, manifests["reading"])
    preserved = skills(b, pin, manifests["retention"])
    decision = verdict(first, other, qa, preserved)
    charges = summary(cards, b)
    cost = c.src.receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            trial=b["trial"],
            fits=b["fits"],
            primary=b["news"],
            protocol=c.data.PROTOCOL,
            previous=b["previous"],
            freeze=pin,
            assessments=dict(wmt21=primary, **manifests),
            responses=outputs,
            decision=decision,
            primary_tests=first,
            earlier_tests=other,
            reading=qa,
            skills=preserved,
            inventory={a: card["inventory"] for a, card in cards.items()},
            baseline=BASELINE,
            weight_ratio=BASELINE / c.original.interface.TOTAL,
            costs=charges,
            cost=cost,
            code=sha(__file__),
        ),
    )
    print("terminal", sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
