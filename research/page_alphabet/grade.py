"""Apply the earlier exact mixed-answer criteria after joint byte closure."""

import sys
import numpy as np
from equisymbol.visual_dialogue import volume
from research.inline_glyphs import choose, learn, grade as old, traces
from research.visual_dialogue import common as c
from . import study as s, seal

DRAWS = 10000


def judge(source, secret, record, book):
    if choose.project(secret) != source or traces.identity(source) != record["source"]:
        raise ValueError("Mismatched source")
    old.verify_reference(secret, book)
    expected = dict(rgb=source["image"], slots=source["rows"])
    scores = []
    for q, answer in zip(secret["questions"], record["turns"], strict=True):
        assert q["question"] == answer["question"]
        methods = {}
        for mode, views in answer["methods"].items():
            grades = {}
            for v, claim in views.items():
                right = claim is not None and expected == claim["input"]
                if v == "supplied" and not right:
                    raise ValueError("Mismatched supplied page")
                grades[v] = old.grade(q["pieces"], claim, right)
            methods[mode] = grades
        scores.append(
            dict(
                variant=q["variant"],
                zh=q["zh"],
                methods=methods,
                question=q["question"],
            )
        )
    return dict(
        pool=source["pool"], rank=source["rank"], kind=secret["kind"], turns=scores
    )


def summarize(cohort, view):
    methods = ("index", "page", "shift") if view == "supplied" else ("index", "page")
    arms = {}
    truth = {}
    ix = np.random.Generator(np.random.PCG64(learn.SEED)).integers(
        len(cohort), size=(DRAWS, len(cohort))
    )

    def ci(x):
        scores = x.mean(axis=1)
        return np.quantile(scores[ix].mean(axis=1), [0.025, 0.975]).tolist()

    for k in methods:
        arms[k], truth[k] = old.summarize(cohort, k, view)
        arms[k]["interval"] = ci(truth[k])
    for mode in methods:
        if mode == "page":
            continue
        x = truth["page"] - truth[mode]
        arms["page_minus_" + mode] = dict(
            mean=float(x.mean()),
            gains=int((x > 0).sum()),
            losses=int((x < 0).sum()),
            interval=ci(x),
        )
    return arms


def result(rows):
    pools = {}
    for name in choose.DOMAINS:
        cohort = [r for r in rows if r["pool"] == name]
        assert len({r["rank"] for r in cohort}) == len(cohort) == 64
        pools[name] = {k: summarize(cohort, k) for k in traces.VIEWS}
    ok = {}
    for k, other in (("index", "page"), ("page", "index")):
        primary = all(r["actual"][k]["paired"] >= 64 for r in pools.values())
        controls = all(
            q["actual"][k][test]["whole"] >= 32
            and (q["actual"][k][test]["whole"] - q["actual"][other][test]["whole"]) * 20
            >= -64
            for test in ("type_only", "picture_only")
            for q in pools.values()
        )
        ok[k] = dict(primary=primary, controls=controls, eligible=primary and controls)
    gain = all(
        q["actual"]["page_minus_index"]["interval"][0] > 0 for q in pools.values()
    )
    return dict(by_domain=pools, eligible=ok, improvement=gain)


def main(pin):
    start = s.begin("result")
    record = s.read("sealed", pin)
    source, actual = seal.reopen(pin)
    bound = record["bindings"] | s.bind(
        s.path("sealed"), s.R / "grade.py", choose.R / "grade.py"
    )
    questions = c.read(choose.SOURCE, s.REQUESTS)
    refs = c.consume(choose.DATA / "answers.jsonl.gz", questions["files"]["answers"])
    with volume.library() as book:
        cases = [
            judge(r, q, a, book) for r, q, a in zip(source, refs, actual, strict=True)
        ]
    scores = result(cases)
    for key, pool in scores["by_domain"].items():
        print(
            key,
            {
                v: {k: row["paired"] for k, row in d.items() if "paired" in row}
                for v, d in pool.items()
            },
            flush=True,
        )
    s.publish(
        "result",
        start,
        bound,
        sealed=pin,
        draws=DRAWS,
        seed=learn.SEED,
        grades=c.rows(s.W / "grades.jsonl.gz", cases),
        **scores,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
