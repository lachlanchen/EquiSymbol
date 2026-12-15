"""Localize changes by the physical action at the opening of each archived reply."""

from collections import Counter, defaultdict
import sys
from time import perf_counter

from research import score_ilm_singles as scored
from research import read_ilm_singles as optical, issue_ilm_singles as emit
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt


CHECK = emit.BASE / "first.json"


def main(pin):
    t = perf_counter()
    root = cpu()
    if CHECK.exists() or not __debug__ or sha(scored.NOTE) != pin:
        raise ValueError("Need the signed primary scores")
    grade = read(scored.NOTE)
    ledger = read(optical.NOTE)
    assert grade["interpretation"] == sha(optical.NOTE)
    freeze = emit.authenticated(ledger["bind"]["raw"])
    sample = {(k[0]["split"], k[0]["ordinal"]): k[0] for k in scored.labels()}
    prior = scored.art.former.sources()
    groups = defaultdict(Counter)
    for raw, rd, row in zip(
        emit.ledger(freeze),
        load_rows(optical.ROWS, ledger["readings"]),
        load_rows(scored.ROWS, grade["grades"]),
        strict=True,
    ):
        split, index, layout = row["split"], row["uid"], row["layout"]
        assert all((z["split"], z["uid"], z["layout"]) == (split, index, layout) for z in (rd, raw))
        key = prior[index // 4][0] if split == "previous" else sample[split, index // 4]
        name = key["head"]
        assert len(name) == 1
        tally = groups[split + "_" + layout]
        tally["n"] += 1
        x = row["grades"]
        how = {}
        initial = {}
        for arm in ("original", "continued", "single"):
            out = rd["outputs"][arm]["reader"]
            wire = raw["replies"][arm]
            check = row["hash"][arm] == out["hash"] == (wire or {}).get("answer")
            assert check
            verb = None if not wire or not wire["trace"] else wire["trace"][0]["verb"]
            act = {0: "draw", 1: "lift"}.get(verb, "other")
            start = out["valid"] and out["raw"].startswith(name)
            assert not start or x[arm]["name"]
            how[arm] = act
            initial[arm] = start
            tally[arm + "_" + act] += 1
            tally[arm + "_starts"] += int(start)
            tally[arm + "_starts_complete"] += int(start and x[arm]["main"])
            tally[arm + "_anywhere_only_complete"] += int(not start and x[arm]["main"])
        for tag, positive in (
            ("name", lambda a: x[a]["name"]),
            ("starts", initial.__getitem__),
            ("pictures", lambda a: x[a]["pictures"]),
        ):
            a, b = positive("original"), positive("single")
            if a != b:
                sub = tag + ("_lost" if a else "_won")
                tally[sub] += 1
                tally[sub + "_" + how["original"] + "_" + how["single"]] += 1
                tally[sub + "_" + row["language"]] += 1
    assert len(groups) == 5 and sum(o["n"] for o in groups.values()) == 3072
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(CHECK, dict(result=pin, code=sha(__file__), groups=groups, cost=cost))
    print(sha(CHECK), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
