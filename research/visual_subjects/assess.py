"""Compare complete illustrated answers with the same earlier experiments."""

from collections import Counter
from time import perf_counter
import sys

from research.asking_with_ink import recount
from .library import prior, inspect, verify, load_rows, save_rows
from .train import PUBLIC, PRIVATE, sha, t, write

ORIGINAL = "fa939f7098e6b188e0e9b01bb7cec3a7118b9a9b1b317b56fee05e527cb625db"
OUTPUT = PUBLIC / "reading.json"
ANSWERS = PRIVATE / "reading.jsonl.gz"
RESULT = PUBLIC / "result.json"
GRADES = PRIVATE / "outcomes.jsonl.gz"


def program():
    return prior.program() | {
        p: sha(p)
        for p in [
            "research/visual_subjects/assess.py",
            "research/visual_subjects/library.py",
            "research/asking_with_ink/assess.py",
            "research/asking_with_ink/recount.py",
        ]
    }


def read(pin):
    start = perf_counter()
    root = t.bounds(8, False)
    assert not OUTPUT.exists() and not ANSWERS.exists()
    doc, visits, registry = verify(pin)
    events = Counter()
    stamp = save_rows(ANSWERS, inspect(doc, visits, registry, events))
    assert events["observations"] == sum(1 for _ in load_rows(ANSWERS, stamp)) == 1024
    write(
        OUTPUT,
        dict(freeze=pin, signals=stamp, events=events, code=program(), cost=prior.limits(root, start)),
    )
    print("terminal", sha(OUTPUT), flush=True)


def join(visits, answers):
    previous = t.require(prior.RESULT, ORIGINAL)
    baseline = load_rows(prior.GRADES, previous["ledger"])
    for fresh, old in zip(prior.examples(visits, answers), baseline, strict=True):
        assert all(fresh[k] == old[k] for k in ("uid", "family", "language", "reverse"))
        assert all(fresh["grades"][k] == old["grades"][k] for k in ("given", "guided", "pointer"))
        fresh["grades"]["prompt"] = old["grades"]["query"]
        yield fresh


def summary(rows):
    first, _ = prior.summary(rows)
    surrogate = [dict(r, grades=dict(r["grades"], guided=r["grades"]["prompt"])) for r in rows]
    second, _ = prior.summary(surrogate)
    for code in first:
        for name in ("outcomes", "query_minus"):
            first[code][name]["prompt"] = second[code][name]["guided"]
    return first


def requirements(stats, development):
    checks = {"third": 3 * stats["all"]["outcomes"]["query"]["main"] >= 1024}
    for lang in ("en", "zh"):
        m = stats[lang]
        checks[lang + "_prompt"] = m["query_minus"]["prompt"]["ci"][0] > 0
        checks[lang + "_supplied"] = (
            m["outcomes"]["given"]["main"] - m["outcomes"]["query"]["main"]
        ) * 100 <= 3 * m["n"]
    passed = all(checks.values())
    return dict(
        illustrated_pass=passed,
        checks=checks,
        development_pass=development,
        recommend=passed and development,
    )


def grade(pin, titles):
    start = perf_counter()
    root = t.bounds(8, False)
    assert not RESULT.exists()
    data = t.require(OUTPUT, pin)
    assert program() == data["code"]
    doc, visits, _ = verify(data["freeze"])
    dev = t.require(PUBLIC / "titles.json", titles)
    assert dev["fit"] == doc["bindings"]["fit"]
    answers = list(load_rows(ANSWERS, data["signals"]))
    assert len(answers) == 1024
    booked = save_rows(GRADES, join(visits, answers))
    stats = summary(list(load_rows(GRADES, booked)))
    assert [stats["all"]["outcomes"][k]["main"] for k in ("prompt", "guided", "given", "pointer")] == [
        216,
        83,
        477,
        548,
    ]
    decision = requirements(stats, dev["development_pass"])
    write(
        RESULT,
        dict(
            reading=pin,
            freeze=data["freeze"],
            titles=titles,
            earlier=ORIGINAL,
            ledger=booked,
            seed=prior.SEED,
            draws=prior.DRAWS,
            code=program(),
            results=stats,
            decision=decision,
            cost=prior.limits(root, start),
        ),
    )
    print("terminal", sha(RESULT), flush=True)


def audit(pin):
    start = perf_counter()
    root = t.bounds(8, False)
    target = PUBLIC / "verification.json"
    assert not target.exists()
    counts = recount.verify(PUBLIC, pin)
    assert counts["verified_intervals"] == 12
    doc = t.require(RESULT, pin)
    assert (
        requirements(
            doc["results"], t.require(PUBLIC / "titles.json", doc["titles"])["development_pass"]
        )
        == doc["decision"]
    )
    write(target, dict(pin=pin, counts=counts, code=program(), cost=prior.limits(root, start)))
    print("terminal", sha(target), flush=True)


if __name__ == "__main__":
    {"read": read, "grade": grade, "audit": audit}[sys.argv[1]](*sys.argv[2:])
