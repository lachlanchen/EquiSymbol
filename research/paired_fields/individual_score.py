"""Recheck unpadded individual answers, retaining every test family."""

import sys
from . import individual as s, grade, metrics
from .study import E, R, c, read, begin, close, plan


def decision(table, picked):
    if all(
        table[k][picked]["minus"]["public"]["ci"][0] > 0 for k in ("form", "passage")
    ):
        return picked
    return "public"


def run(pin):
    tick = begin("individual-result")
    solo = read("individual", pin)
    bank, result, picked, weights = s.select(solo["result"], solo["protocol"])
    if (picked, weights, result["freeze"]) != (
        solo["selected"],
        solo["weights"],
        solo["freeze"],
    ):
        raise ValueError("Wrong comparison")
    code = plan(
        R / "individual.py", R / "grade.py", R / "metrics.py", R / "individual_score.py"
    )
    data = dict(
        bindings=code,
        individual=pin,
        result=solo["result"],
        selected="public",
        candidate=picked,
        agreement={},
    )
    if picked != "public":
        arms = ("public", picked)
        if set(solo["runs"]) != set(arms):
            raise ValueError("Need both original models")
        output = {a: s.replay(bank, s.OUTPUT / a, solo["runs"][a]) for a in arms}
        full, infos, refs = grade.gold(solo["freeze"], result["prior"])
        previous = grade.all_answers(full, infos)
        replies = {}
        for a, records in output.items():
            replies[a] = [r["record"] for r in records]
            prior = [previous[a][r["row"]] for r in records]
            same = [
                x["visible"] == y["visible"]
                and x["size"] == y["size"]
                and x["stop"] == y["stop"]
                for x, y in zip(replies[a], prior, strict=True)
            ]
            data["agreement"][a] = dict(
                requests=len(same),
                same=sum(same),
                token_and_stop=sum(
                    x["feedback"] == y["feedback"] and x["stop"] == y["stop"]
                    for x, y in zip(replies[a], prior, strict=True)
                ),
            )
        cases = [d for d in bank.src["panel"] if d["lang"] in s.LANGS]
        scores = grade.compare(cases, replies, refs)
        table = metrics.measure(scores, arms)
        data.update(
            table=table,
            selected=decision(table, picked),
            rows=c.rows(E / "individual-grades.jsonl.gz", scores),
        )
    elif solo["runs"]:
        raise ValueError("No selected intervention")
    close("individual-result", tick, **data)


if __name__ == "__main__":
    run(*sys.argv[1:])
