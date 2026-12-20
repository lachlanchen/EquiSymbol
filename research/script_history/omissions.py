"""Recount original mark sequences without interpreting stage names or fitting."""

from collections import Counter
import sys
from . import records as log
from .records import c, d

SCORE = d.E / "result.json"
OUT = d.E / "omissions.json"


def events(target, got, ended):
    a, b = Counter(target), Counter(got)
    assert len(target) == len(a) > 0
    duplicate = sum(b.values()) - len(b)
    wrong = sum(n for k, n in b.items() if k not in a)
    absent = len(set(a) - set(b))
    return dict(
        n=1,
        wanted=len(target),
        emitted=len(got),
        extra_copies=duplicate,
        foreign=wrong,
        lost=absent,
        misses_at_least_one=absent > 0,
        repeats=duplicate > 0,
        not_in_set=wrong > 0,
        length=len(got) == len(target),
        exact=ended and target == got,
        set_in_any_order=ended and a == b,
        only_order=ended and a == b and target != got,
        exact_reverse=ended and target[::-1] == got and len(target) > 1,
    )


def run(pin):
    tick = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    score = c.read(SCORE, pin)
    frozen = c.read(log.SEAL, score["freeze"])
    source = c.read(d.SOURCE, frozen["inputs"][0])
    keys = list(
        c.consume(d.DATA / "references.jsonl.gz", source["files"]["references"])
    )
    output = {}
    for arm, address in zip(log.ARMS, frozen["replies"], strict=True):
        path, folder = log.locations(arm)
        release = c.read(path, address)
        rows = c.consume(folder / log.FILES[0], release["files"][log.FILES[0]])
        stages = output[arm] = {
            v: Counter() for v in ("clear", "move", "shorter", "blind")
        }
        for k in keys:
            row = next(rows)
            assert row["source"]["rank"] == k["rank"]
            assert len(row["turns"]) == 4
            for i, turn in enumerate(row["turns"]):
                for name, tally in stages.items():
                    expected = k["originals"][name]
                    assert len(expected) == k["counts"] - (name == "shorter")
                    target = expected[::-1] if i % 2 else expected
                    answer = turn["views"][name]["answer"]
                    tally.update(
                        events(target, answer["marks"], answer["stop"] == "stop")
                    )
        for name, tally in stages.items():
            measured = score["groups"]["new"]["counts"][arm]["views"][name]
            assert (tally["exact"], tally["emitted"], tally["n"]) == (
                measured["right"],
                measured["returned"],
                4 * len(keys),
            )
            assert tally["set_in_any_order"] == tally["only_order"] + tally["exact"]
    data = dict(
        result=pin,
        bindings=c.pins([SCORE, log.SEAL, d.R / "omissions.py"]),
        outcomes=output,
        cost=c.cost(tick),
    )
    print("recount", c.save(OUT, data), output["remove"]["clear"])


if __name__ == "__main__":
    run(*sys.argv[1:])
