"""Count complete source quotations, after closing both trained readers."""

from collections import defaultdict, Counter
from itertools import product
import sys
import numpy as np
from equisymbol.visual_dialogue import ink
from research.ink_span import grade as earlier, panels, sheets
from research.ink_span.grade import column_ids, targets, bounds, locate, exact, contrast
from . import study as w, seal, read
from .study import c, s

FLAGS = w.A / "observations.jsonl.gz"
SEED = 20270105
DRAWS = 10000


def join(closed):
    rec = w.read("closed", closed)
    assert rec["closed"] and not rec["joined"] and rec["n"] == 6600
    _, vision = seal.closure(rec["vision"])
    proof = s.load("recount", w.SPLIT[1])
    assert proof["matched"] and rec["roster"] == w.SPLIT[0]
    res = s.load("result", proof["result"])
    historic = s.load("closed", res["closed"])
    assert historic["roster"] == rec["roster"]
    pages, answers, _, _ = earlier.alternatives(historic, historic["plain"])
    prior = {
        (r["corpus"], r["i"], r["j"], r["face"]): r
        for r in c.consume(earlier.FLAGS, res["observations"])
    }
    assert len(prior) == 1100
    fit = w.read("whole", vision["whole"])
    return pages, answers, vision, prior, fit["total"]


def evaluate(pages, answers, vision, prior):
    control = earlier.earlier(answers)
    raw = defaultdict(dict)
    for r in c.consume(read.LEDGER, vision["ledger"]):
        k = r["corpus"], r["i"], r["j"], r["face"]
        slot = r["arm"], r["view"]
        assert slot not in raw[k]
        raw[k][slot] = r
    assert len(raw) == 1100
    for page in pages:
        corpus, i = page["corpus"], page["i"]
        for j, face in product((0, 1), s.STYLES):
            key = (corpus, i, j)
            fields = raw[key + (face,)]
            assert len(fields) == 6
            src, marks = sheets.form(page["passage"], page["queries"][j], face)
            assert (
                ink.visual_hash(src)
                == page["hashes"][j][face]["normal"]
                == prior[key + (face,)]["source"]
            )
            active = column_ids(src)
            physical = [m for m in marks if m.role == 1]
            accepted = targets(physical, answers[key])
            # In the original passage a compact sequence of character boxes
            # includes every dark column between the two outside edges.
            allowed = [
                (
                    bounds(active, *physical[a].box)[0],
                    bounds(active, *physical[b - 1].box)[1],
                )
                for a, b in accepted
            ]
            assert all(i0 < i1 for i0, i1 in allowed)
            outcomes = {}
            for (arm, view), line in fields.items():
                assert line["source"] == page["hashes"][j][face][view]
                ans = line["reply"]
                boxes = ans["passage"]
                hit, possible = exact(
                    [] if view == "no_passage" else allowed,
                    locate(active, boxes),
                    ans["span"],
                )
                if hit:
                    assert ans["status"] == "complete"
                outcomes[arm + "_" + view] = dict(
                    exact=hit,
                    attainable=possible,
                    stop=ans["status"],
                    seconds=line["time"],
                    n_passage=len(boxes),
                    n_question=len(ans["question"]),
                    sequence=ans["eqg"],
                    png=ans["png"],
                    width=ans["span"][1] - ans["span"][0] if ans["span"] else 0,
                )
            yield dict(
                corpus=corpus,
                i=i,
                j=j,
                face=face,
                source=page["hashes"][j][face]["normal"],
                gold_occurrences=len(allowed),
                plane=control[key + (face,)],
                previous=prior[key + (face,)]["outputs"]["predict_normal"]["exact"],
                outputs=outcomes,
            )


def summary(rows, n):
    assert len(rows) == n * 4
    vector = {}
    table = {}
    for arm in ["plane", "previous", *rows[0]["outputs"]]:
        native = arm not in ("plane", "previous")
        detail = [r["outputs"][arm] for r in rows] if native else []
        hits = [r["exact"] for r in detail] if native else [r[arm] for r in rows]
        grid = np.asarray(hits, dtype=bool).reshape(n, 2, 2)
        both = grid.all(1)
        vector[arm] = both.all(1)
        d = dict(
            pages=int(vector[arm].sum()),
            both=both.sum(0).tolist(),
            each=grid.sum((0, 1)).tolist(),
            total=sum(hits),
            question_both=int(grid.all(2).sum()),
        )
        if native:

            def first(flag):
                return next(
                    (
                        {k: r[k] for k in ("i", "j", "face", "source")}
                        | {
                            k: r["outputs"][arm][k]
                            for k in ("png", "sequence", "attainable", "stop")
                        }
                        for r in rows
                        if r["outputs"][arm]["exact"] == flag
                    ),
                    None,
                )

            d.update(
                attainable=sum(r["attainable"] for r in detail),
                stops=Counter(r["stop"] for r in detail),
                photos=len(detail),
                first_miss=first(False),
                first_success=first(True),
            )
        table[arm] = d

    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = rng.integers(n, size=(DRAWS, n))
    comparisons = {
        f"{a}_vs_{b}": contrast(vector[a], vector[b], samples)
        for a, b in (
            ("whole_normal", "point_normal"),
            ("whole_normal", "plane"),
            ("point_normal", "plane"),
            ("whole_normal", "previous"),
            ("point_normal", "previous"),
        )
    }
    gate = dict(
        quarter=4 * table["whole_normal"]["pages"] >= n,
        parity=comparisons["whole_normal_vs_plane"]["interval"][0] > -0.05,
        **{
            v: table["whole_" + v]["total"] <= 0.05 * 4 * n
            for v in ("no_question", "no_passage")
        },
    )
    return dict(
        documents=n,
        all=table,
        paired=comparisons,
        tests=gate,
        qualified=all(gate.values()),
    )


def main(closed):
    t, b = w.begin(
        "result",
        w.path("closed"),
        w.R / "grade.py",
        w.R / "seal.py",
        w.R / "read.py",
        s.R / "grade.py",
        s.R / "panels.py",
        s.R / "sheets.py",
        s.file("recount"),
        s.BIPAR / "recount.json",
        s.EXAMS / "recount.json",
    )
    pages, answers, vision, prior, params = join(closed)
    rows = list(evaluate(pages, answers, vision, prior))
    assert len(rows) == 1100
    corpora = {}
    for group, n in panels.SIZES.items():
        block = [r for r in rows if r["corpus"] == group]
        assert [(r["i"], r["j"], r["face"]) for r in block] == list(
            product(range(n), (0, 1), s.STYLES)
        )
        out = summary(block, n)
        print(
            group,
            {k: a["pages"] for k, a in out["all"].items()},
            out["tests"],
            flush=True,
        )
        corpora[group] = out
    assert [
        (q["all"]["plane"]["pages"], q["all"]["previous"]["pages"])
        for q in corpora.values()
    ] == [(44, 36), (18, 9)]
    tests = {
        k: all(
            x["paired"]["whole_normal_vs_" + k]["interval"][0] > 0
            for x in corpora.values()
        )
        for k in ("plane", "point_normal", "previous")
    }
    tests["size"] = params <= earlier.LIMIT
    tests["documents"] = all(q["qualified"] for q in corpora.values())
    w.emit(
        "result",
        t,
        b,
        closed=closed,
        observations=c.rows(FLAGS, rows),
        corpora=corpora,
        parameters=params,
        tests=tests,
        qualified=tests["documents"] and tests["size"],
        size_ratio=earlier.LARGE / params,
        seed=SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
