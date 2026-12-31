"""Read the correction file after closure only. Unavailable addresses score zero on location."""

from ast import literal_eval
import sys
import numpy as np
from . import study as s, seal
from .study import c, d


def reference(frozen):
    release, requests, rows = seal.collect(frozen["answers"])
    assert release["rank"] == frozen["rank"] and release["replies"] == frozen["rows"]
    keys = c.read(d.V2_FILE, d.V2)
    positions = {
        r["row"]: r for r in d.rows(d.read("reservation", s.ORIGINAL), d.LOCATIONS)
    }
    for (case, q, orders), row in zip(requests, rows, strict=True):
        i = q["row"]
        target = keys[i]
        assert (
            c.digest(target["doc_id"]) == case["name"]
            and target["question"].strip() == q["text"]
        )
        gold = positions[i]
        assert gold["valid"] == (1 <= gold["index"] <= case["count"]) and set(
            literal_eval(target["evidence_pages"])
        ) == {gold["index"]}
        values = {}
        for method, choices in orders.items():
            rank = (
                choices.index(gold["index"]) + 1 if gold["index"] in choices else None
            )
            hit = rank == 1
            exact = complete = False
            if choices:
                response = row["replies"][row["pixels"][str(choices[0])]]["reading"][
                    "reply"
                ]
                complete = response["stop"] == "eos"
                text = c.normalize(response["text"] or "")
                exact = bool(
                    complete and text and text == c.normalize(target["answer"])
                )
            values[method] = dict(
                one=hit,
                five=bool(rank and rank <= 5),
                complete=complete,
                exact=exact,
                joint=hit and exact,
            )
        yield dict(
            row=i,
            group=case["group"],
            valid=gold["valid"],
            browser=case["bytes"] <= 16 << 20,
            items=values,
        )


def paired(rows):
    ids = sorted(set(r["group"] for r in rows))
    groups = [ids.index(r["group"]) for r in rows]
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draw = rng.integers(len(ids), size=(10000, len(ids)))
    result = {}
    for arm in s.METHODS[1:]:
        for measure in ("exact",) if arm == "displaced" else ("five", "joint"):
            v = np.array(
                [
                    int(r["items"]["match"][measure]) - int(r["items"][arm][measure])
                    for r in rows
                ]
            )
            means = np.bincount(groups, weights=v) / np.bincount(groups)
            result[arm + "_" + measure] = dict(
                gain=int((v == 1).sum()),
                loss=int((v == -1).sum()),
                requests=float(v.mean()),
                documents=float(means.mean()),
                ci=np.quantile(means[draw].mean(1), [0.025, 0.975]).tolist(),
            )
    return result


def totals(rows):
    return {
        k: {
            m: sum(r["items"][k][m] for r in rows)
            for m in ("one", "five", "complete", "exact", "joint")
        }
        for k in s.METHODS
    }


def decide(tables, checks):
    main = tables["match"]
    choose = (
        main.get("one", 0) >= 40
        and main.get("five", 0) * 5 >= 112 * 3
        and checks["full_five"]["ci"][0] > 0
    )
    choose_answer = (
        choose
        and checks["full_joint"]["ci"][0] > 0
        and checks["displaced_exact"]["ci"][0] > 0
        and main.get("joint", 0) * 2 >= tables["typed"].get("joint", 0)
    )
    return dict(suggest=choose, auto=choose_answer)


def main(pin):
    t, b = s.start(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.file("freeze"),
        s.file("rank"),
        s.file("answers"),
        s.R / "answer.py",
    )
    frozen = s.read("freeze", pin)
    rows = list(reference(frozen))
    assert len(rows) == 112 and sum(r["valid"] for r in rows) == 109
    tests = paired(rows)
    observed = totals(rows)
    for k, a, b5 in (("full", 19, 52), ("typed", 66, 97)):
        assert observed[k]["one"] == a and observed[k]["five"] == b5
    ui = [r for r in rows if r["browser"]]
    s.end(
        "result",
        t,
        b,
        freeze=pin,
        rank=frozen["rank"],
        answers=frozen["answers"],
        rows=c.rows(s.SCORES, rows),
        all=observed,
        browser=totals(ui),
        within=len(ui),
        beyond=totals([r for r in rows if not r["browser"]]),
        intervals=tests,
        decision=decide(observed, tests),
        requests=len(rows),
        invalid=3,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
