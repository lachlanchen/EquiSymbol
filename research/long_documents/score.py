"""Only this stage and the independent recount read keys after closure."""

from ast import literal_eval
from collections import Counter, defaultdict
from statistics import fmean
import sys
import numpy as np

from research.reading_library import book_result
from . import study as d, write, seal
from .study import c

STAGE = "result"
ROWS = "report.gz"
MAIN = (
    "one",
    "five",
    "ten",
    "rr",
    "answer",
    "joint",
    "book_answer",
    "book_joint",
    "complete",
)
BASE = ("full", "bigram")
TERMS = ("one", "joint")


def grade(text, key, stop, valid):
    actual = c.normalize(text or "")
    return bool(actual and actual == c.normalize(key) and valid and stop in c.STOP)


def measure(prediction, rank, gold):
    answer = prediction["reply"] if prediction else None
    complete = answer is not None and answer["valid"] and answer["stop"] in c.STOP
    exact = answer is not None and grade(
        answer["text"], gold, answer["stop"], answer["valid"]
    )
    permitted = answer is not None and book_result.correct(answer, [gold])
    found = rank == 1
    return dict(
        one=found,
        five=rank is not None and rank <= 5,
        ten=rank is not None and rank <= 10,
        rr=1 / rank if rank else 0.0,
        answer=exact,
        joint=found and exact,
        book_answer=permitted,
        book_joint=permitted and found,
        complete=complete,
    )


def join(closed):
    _, plan, roster, _, order, keys = write.inputs(closed["rank"])
    verified = d.rows(closed, seal.ROWS)
    original = c.read(d.V2_FILE, d.V2)
    index = {q["row"]: (q, src) for src in roster for q in src["questions"]}
    rows = []
    for v in verified:
        i = v["row"]
        request, src = index[i]
        row = original[i]
        assert request["text"] == row["question"].strip() and v["ink"] == request["ink"]
        assert c.digest(row["doc_id"]) == src["name"] and v["group"] == src["group"]
        ref = keys[i]["index"]
        assert set(literal_eval(row["evidence_pages"])) == {ref}
        ok = keys[i]["valid"]
        obs = {}
        for k in d.ALL:
            output = v["arms"].get(k)
            if k in d.METHODS:
                ranking = order[i]["results"][k]["order"]
                rank = ranking.index(ref) + 1 if ok else None
                assert output["page"] == ranking[0]
            else:
                rank = (1 if k == "given" else None) if ok else None
                assert (output is not None) == ok
            obs[k] = measure(output, rank, row["answer"])
        rows.append(
            dict(
                row=i,
                group=v["group"],
                tags=sorted(set(literal_eval(row["evidence_sources"]))),
                format=row["answer_format"],
                valid=ok,
                answers=obs,
            )
        )
    assert len({r["row"] for r in rows}) == len(rows) == plan["requests"]
    return rows


def numbers(rows):
    return {
        k: {event: sum(q["answers"][k][event] for q in rows) for event in MAIN}
        for k in d.ALL
    }


def summary(rows):
    pool = defaultdict(list)
    for q in rows:
        pool[q["group"]].append(q)
    arrays = np.array(
        [
            [
                [fmean(q["answers"][k][event] for q in pool[j]) for event in MAIN]
                for k in d.ALL
            ]
            for j in sorted(pool)
        ],
        np.float64,
    )
    means = arrays.mean(axis=0)
    doc = {
        k: dict(zip(MAIN, line.tolist(), strict=True))
        for k, line in zip(d.ALL, means, strict=True)
    }
    idx = np.random.default_rng(d.SEED).integers(len(pool), size=(10_000, len(pool)))

    def delta(k, r, e):
        vec = (
            arrays[:, d.ALL.index(k), MAIN.index(e)]
            - arrays[:, d.ALL.index(r), MAIN.index(e)]
        )
        lo, hi = np.percentile(vec[idx].mean(-1), [2.5, 97.5])
        return dict(
            mean=float(vec.mean()),
            low=float(lo),
            high=float(hi),
            gains=sum(q["answers"][k][e] and not q["answers"][r][e] for q in rows),
            losses=sum(q["answers"][r][e] and not q["answers"][k][e] for q in rows),
        )

    count = numbers(rows)
    comparisons = {}
    decision = {}
    for k in d.METHODS:
        refs = list(BASE)
        if k.startswith("joint_"):
            refs.extend(("chain", k[6:]))
        comparisons[k] = {r: {e: delta(k, r, e) for e in TERMS} for r in refs if r != k}
        decision[k] = {
            e: (
                len(pool) >= 48
                and k not in BASE
                and doc[k][e] > 0.5
                and count[k][e] > len(rows) / 2
                and all(w[e]["low"] > 0 for w in comparisons[k].values())
            )
            for e in TERMS
        }
    evidence = delta("given", "displaced", "answer")
    return dict(
        requests=len(rows),
        documents=len(pool),
        counts=count,
        equal=doc,
        paired=comparisons,
        supplied_minus_displaced=evidence,
        positive=decision,
        sensitive=len(pool) >= 48 and evidence["low"] > 0,
    )


def main(pin):
    tick, bind = d.begin(
        STAGE,
        d.path("seal"),
        d.R / "seal.py",
        d.path("write"),
        d.R / "score.py",
        d.b.R / "book_result.py",
        *write.FILES,
    )
    closed = d.read("seal", pin)
    release = d.read("write", closed["write"])
    assert closed["rank"] == release["rank"] and closed["logical"] == release["logical"]
    # Rehash every answer archive before the first reference join.
    for key in release["files"]:
        d.file(release, key)
    rows = join(closed)
    valid = [r for r in rows if r["valid"]]
    labels = sorted({s for r in rows for s in r["tags"]})
    by = {}
    for s in labels:
        picked = [r for r in rows if s in r["tags"]]
        by[s] = dict(n=len(picked), counts=numbers(picked))
    report = summary(rows)
    filtered = summary(valid)
    files = {ROWS: c.rows(d.W / ROWS, rows)}
    assert d.rows(dict(files=files), ROWS) == rows
    print("joint", {k: report["counts"][k]["joint"] for k in d.ALL}, flush=True)
    d.publish(
        STAGE,
        tick,
        bind,
        seal=pin,
        files=files,
        all=report,
        valid=filtered,
        source_tags=by,
        formats=dict(Counter(r["format"] for r in rows)),
        unattainable=len(rows) - len(valid),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
