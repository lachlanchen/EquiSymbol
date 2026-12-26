"""Joint closure before reference access. One vote per article across both printed versions."""

import sys
from itertools import combinations
from collections import Counter
import numpy as np
from research.visual_dialogue import common as c
from research.recent_reading import grade as news
from research.printed_language import grade as pilot
from . import study as s, pairs, draw, seal

SEED = 1200792
DRAWS = 10000
ALPHA = 0.025
LEDGER = s.W / "grades.jsonl.gz"


def inputs(pin, restore=False):
    closed = s.read("sealed", pin)
    native = seal.validate(closed, restore_again=restore)
    assert (
        not closed["labels_read"]
        and closed["prior_exact"] == 576
        and set(closed["arms"]) == set(s.ARMS)
    )
    # Only here, after closure, may the reserved words and prior keys enter.
    data = s.read("data", closed["data"])
    p = s.read("pairs", data["pairs"])
    assert p["eligible"] and p["reserved"] * 4 == data["test"]

    def load(x):
        return c.consume(x, p["files"][x.name])

    targets = []
    for i, (ident, r, a) in enumerate(
        zip(p["roster"], load(pairs.RESERVED), load(pairs.ANSWERS), strict=True)
    ):
        assert (
            ident == dict(id=r["id"], article=r["article"])
            and r["id"] == a["id"]
            and r["ordinal"] == i
        )
        x = []
        for q, t in zip(r["examples"], a["answers"], strict=True):
            assert q["source"] == t["source"]
            off, z = t["offset"], t["answer"]
            assert (
                z
                and r["passage"][off : off + len(z)] == z
                and r["passage"].count(z) == 1
            )
            x.append(z)
        assert len(x) == 2 and x[0] != x[1]
        targets.append((r, x))
    assert len(targets) == p["reserved"]
    for src in pilot.project.SOURCES.values():
        path = pilot.s.PARENT / "artifacts" / src / "references.json"
        refs = c.read(path, pilot.KEYS)["reference_rows"]
    pool = {r["id"]: r for r in refs if r["kind"] == "qa"}
    assert len(pool) == 32
    plan = news.s.read("data", closed["news"])
    reports = news.s.read("panel", plan["panel"])
    labels = c.read(news.s.W / "annotations.json", reports["annotations"])
    return closed, native, targets, pool, reports, labels


def test_rows(native, targets):
    n = len(targets)
    for r in native:
        i = r["article"]
        j = r["question"]
        assert 0 <= i < n and j in (0, 1)
        src, answer = targets[i]
        assert r["case"] == src["id"] and r[
            "row"
        ] == 4 * i + 2 * j + draw.LAYOUTS.index(r["layout"])
        img = draw.page(src["passage"], src["examples"][j]["question"], r["layout"])
        assert r["images"] == [r["source"]] == [draw_hash(img)]
        st = r["stop"] in c.STOP
        assert 1 <= r["steps"] <= 128 and (st or r["steps"] == 128)
        if r["clear"]:
            assert len(r["answer"]) == r["size"]
        legal = bool(r["clear"] and st and r["size"] <= 128)
        clean = pilot.normalized(r["answer"] or "")
        yield dict(
            arm=r["arm"],
            article=i,
            question=j,
            layout=r["layout"],
            packet=r["packet"],
            stopped=st,
            clear=r["clear"],
            within=r["size"] <= 128,
            eligible=legal,
            exact=legal and clean == pilot.normalized(answer[j]),
            other=legal and clean == pilot.normalized(answer[1 - j]),
            steps=r["steps"],
            size=r["size"],
        )


def draw_hash(img):
    from equisymbol.visual_dialogue.ink import visual_hash

    return visual_hash(img)


def stats(rows, n):
    assert len(rows) == 4 * n
    g = {(r["article"], r["question"], r["layout"]): r for r in rows}
    assert len(g) == 4 * n
    fields = (
        "stopped",
        "clear",
        "within",
        "eligible",
        "exact",
        "other",
        "steps",
        "size",
    )
    views = {}
    passed = np.ones((n, 2), dtype=bool)
    for layout in draw.LAYOUTS:
        group = [r for r in rows if r["layout"] == layout]
        questions = [[g[j, k, layout] for k in (0, 1)] for j in range(n)]
        a = np.array([[x["exact"] for x in both] for both in questions], dtype=bool)
        passed &= a
        views[layout] = dict(
            n=2 * n,
            pair=int(a.all(1).sum()),
            by_question=a.sum(0).tolist(),
            **{k: sum(r[k] for r in group) for k in fields},
        )
    v = passed.all(1).astype(np.int8)
    return dict(
        views=views,
        pages=n,
        four=int(v.sum()),
        matched_questions=int(passed.sum()),
        histogram=[
            sum(
                sum(int(g[j, k, z]["exact"]) for k in (0, 1) for z in draw.LAYOUTS) == i
                for j in range(n)
            )
            for i in range(5)
        ],
    ), v


def paired(v, ref, indices):
    d = v - ref
    lo, hi = np.quantile(d[indices].mean(1), [ALPHA / 2, 1 - ALPHA / 2])
    return dict(
        measure="four",
        n=len(v),
        lower=float(lo),
        upper=float(hi),
        gain=int((d == 1).sum()),
        loss=int((d == -1).sum()),
        delta=float(d.mean()),
    )


def pilot_summary(group):
    scores = {}
    for k in draw.LAYOUTS:
        for v in ("normal", "passage_blank", "question_blank"):
            scores[k + "/" + v] = pilot.summary(
                [r for r in group if (r["layout"], r["view"]) == (k, v)]
            )
    # Book continuation is outside this study. Do not manufacture a pass.
    check = pilot.decision(scores | {"book/normal": dict(complete=0)})
    check["criteria"]["long"] = None
    check["qa_only"] = all(v for k, v in check["criteria"].items() if k != "long")
    check["passed"] = None
    return dict(groups=scores, decision=check)


def summarize(native, targets, pool, reports, labels):
    def panel(k):
        return [r for r in native if r["panel"] == k]

    t = list(test_rows(panel("reserved"), targets))
    p = pilot.evaluate(panel("pilot"), None, pool)
    z = list(news.evaluate(panel("news"), reports, labels))
    assert len(t) + len(p) + len(z) == len(native)
    v = {}
    summaries = {}
    n = len(targets)
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(DRAWS, n))
    for a in s.ARMS:

        def select(x):
            return [r for r in x if r["arm"] == a]

        held, v[a] = stats(select(t), n)
        pilot_check = pilot_summary(select(p))
        report, _ = news.outcome(select(z), reports)
        good = (
            report["printed"]["four"] >= 16
            and max(report["views"][k]["exact"] for k in ("no_article", "no_question"))
            <= 8
        )
        summaries[a] = dict(
            reserved=held, pilot=pilot_check, news=report, news_floor=good
        )
    effects = {}
    differences = {}
    for base, arm in combinations(s.ARMS, 2):
        d = paired(v[arm], v[base], idx)

        def prop(k):
            return summaries[k]["reserved"]["views"]["proportional"]["exact"]

        safe = prop(arm) >= prop(base)
        decision = d["lower"] > 0 and (safe or base != "plane")
        effects[arm + "-" + base] = dict(
            **d,
            proportional_retained=safe,
            passed=decision,
            primary=base == "plane",
            news_floor=summaries[arm]["news_floor"],
            reliable=decision and summaries[arm]["news_floor"],
        )
        for name in seal.write.PANELS:
            x = [r for r in panel(name) if r["arm"] == base]
            y = [r for r in panel(name) if r["arm"] == arm]
            changes = Counter()
            for q, r in zip(x, y, strict=True):
                assert (q["row"], q["case"], q["images"]) == (
                    r["row"],
                    r["case"],
                    r["images"],
                )
                for k in ("packet", "raw", "visible", "stop", "answer"):
                    changes[k] += int(q[k] != r[k])
            differences[arm + "-" + base + "/" + name] = dict(n=len(x), **changes)
    return dict(scores=summaries, effects=effects, changed=differences), [
        dict(r, panel=a)
        for a, data in zip(seal.write.PANELS, (t, p, z), strict=True)
        for r in data
    ]


def main(pin):
    start = s.begin("result")
    receipt, native, *data = inputs(pin)
    detail, grades = summarize(native, *data)
    b = receipt["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        pilot.s.R / "grade.py",
        news.s.R / "grade.py",
        news.s.path("panel"),
    )
    s.publish(
        "result",
        start,
        b,
        sealed=pin,
        private=c.rows(LEDGER, grades),
        seed=SEED,
        draws=DRAWS,
        level=1 - ALPHA,
        answers=len(grades),
        held_pages=len(data[0]),
        **detail,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
