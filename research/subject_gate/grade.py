"""Score complete ocular series and paired subject reversals only after closure."""

from collections import defaultdict
from itertools import islice
import sys
import numpy as np
from research.book_history import score, directory
from . import study as s, review, emit, questions
from .study import c, h

GRADES = s.WORK / "judged.gz"
FIELDS = ("issued", "pointer", "page", "complete")
STRATA = ("direct", "pair", "glyph", "en", "zh", "appeared", "unseen")
# For all tables, 'en', 'zh', 'appeared' and 'unseen' condition direct queries only.


def outcomes(f):
    assert f["verified"]
    panel = s.read("panel", f["panel"])
    _, index = directory.get(s.OLD["directory"])
    earlier, old = score.references(s.OLD["review"])
    recent = list(c.consume(review.TARGETS, panel["targets"]))
    records = iter(c.consume(emit.FILES, f["ledger"]))
    for tag, pool, roster in [
        ("new", recent, list(questions.prompts(recent, h.BOOKS))),
        ("retained", earlier, old),
    ]:
        group = {}
        for edition in h.BOOKS:
            indexable = [
                r["ordinal"] for r in pool if r["eligible"] and r["book"] == edition
            ]
            group.update({ord_: j // 2 for j, ord_ in enumerate(indexable)})
        for i, (q, r) in enumerate(
            zip(roster, islice(records, len(roster)), strict=True)
        ):
            assert r["panel"] == tag and i == r["ordinal"]
            assert review.render(q) == r["image"]
            target = pool[q["target"]]
            assert target["book"] == q["edition"]
            if q["kind"] == "pair":
                assert group[q["target"]] == q["pair"]
            key = target["book"], target["page"]
            # The new manual panel has geometry but no caption annotations.
            # This is exactly the geometry test used by book_history.score.measurable.
            found = index.by_id[key]["record"]["items"]
            truth = len(found) == len(target["boxes"]) > 0 and all(
                score.intersection(u["box"], v) >= 0.5
                for u, v in zip(found, target["boxes"])
            )
            grades = {}
            for arm, k in r["choose"].items():
                a = r["calls"][k]
                item = a["match"]["answer"]
                right = item is not None and (item["edition"], item["page"]) == key
                grades[arm] = dict(
                    issued=item is not None,
                    pointer=a["question"]["nominated"] == target["head"],
                    page=right,
                    complete=right and truth,
                )
            exposure = (
                panel["subjects"][q["target"]]["shown"] if tag == "new" else False
            )
            yield dict(
                panel=tag,
                i=i,
                book=target["book"],
                group=group[q["target"]],
                subject=q["target"],
                kind="glyph" if q["language"] == "glyph" else q["kind"],
                language=q["language"],
                face=q["print"],
                appeared=exposure,
                grades=grades,
                second={k: x == "pair" for k, x in r["choose"].items()},
            )
    assert next(records, None) is None


def summary(rows):
    blocks = defaultdict(list)
    totals = {}
    for r in rows:
        if r["kind"] != "glyph":
            blocks[r["book"], r["group"], r["kind"], r["language"]].append(r)
    for k in STRATA:
        if k in ("en", "zh"):
            sample = [x for x in rows if x["kind"] == "direct" and x["language"] == k]
        elif k in ("appeared", "unseen"):
            sample = [
                x
                for x in rows
                if x["kind"] == "direct" and x["appeared"] == (k == "appeared")
            ]
        else:
            sample = [x for x in rows if x["kind"] == k]
        totals[k] = dict(
            n=len(sample),
            **{
                a: dict(
                    **{f: sum(r["grades"][a][f] for r in sample) for f in FIELDS},
                    pair_calls=sum(r["second"][a] for r in sample),
                )
                for a in s.ARMS
            },
        )
    keys = sorted({k[:2] for k in blocks})
    assert len(blocks) == 4 * len(keys)
    for r in blocks.values():
        assert len(r) == 4 and len({(x["subject"], x["face"]) for x in r}) == 4
    matrices = {
        a: np.asarray(
            [
                [
                    [
                        all(
                            x["grades"][a]["complete"] for x in blocks[book, i, k, lang]
                        )
                        for lang in ("zh", "en")
                    ]
                    for k in ("direct", "pair")
                ]
                for book, i in keys
            ],
            dtype=np.int64,
        )
        for a in s.ARMS
    }
    groups = dict(
        n=len(keys),
        **{
            a: dict(
                single=int(m[:, 0].sum()),
                pair=int(m[:, 1].sum()),
                total=int(m.sum()),
                all_four=int(m.all((1, 2)).sum()),
            )
            for a, m in matrices.items()
        },
    )
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    ids = np.concatenate(
        [
            rng.choice(
                j := [i for i, x in enumerate(keys) if x[0] == b], size=(10000, len(j))
            )
            for b in h.BOOKS
        ],
        1,
    )
    contrasts = {}
    for key in ("single", "pair", "count"):
        d = matrices["visual"] - matrices[key]
        samples = d.mean((1, 2))
        estimates = samples[ids].mean(1)
        contrasts[key] = dict(
            gain=int((d == 1).sum()),
            loss=int((d == -1).sum()),
            delta=float(samples.mean()),
            interval=np.quantile(estimates, [0.025, 0.975]).tolist(),
        )
    loss = sum(
        r["kind"] == "glyph"
        and r["grades"]["single"]["complete"]
        and not r["grades"]["visual"]["complete"]
        for r in rows
    )
    return dict(requests=totals, groups=groups, changes=contrasts, lost_isolated=loss)


def decision(result):
    fresh = result["new"]
    count = fresh["requests"]["direct"]
    checks = dict(
        half=2 * count["visual"]["complete"] >= count["n"],
        against_single=fresh["changes"]["single"]["interval"][0] > 0,
        against_pair=fresh["changes"]["pair"]["interval"][0] > 0,
        count_control=fresh["changes"]["count"]["delta"] >= 0,
    )
    for k, z in result.items():
        groups = z["groups"]
        direct = z["requests"]["direct"]
        checks[k + "_coverage"] = groups["n"] >= 16
        checks[k + "_isolated"] = not z["lost_isolated"]
        checks[k + "_direct"] = (
            100 * (direct["single"]["complete"] - direct["visual"]["complete"])
            <= 3 * direct["n"]
        )
        checks[k + "_reversals"] = (
            100 * (groups["pair"]["pair"] - groups["visual"]["pair"])
            <= 10 * groups["n"]
        )
    return dict(
        checks=checks,
        over_count=fresh["changes"]["count"]["interval"][0] > 0,
        selected="visual" if all(checks.values()) else "single",
    )


def main(pin):
    t, b = s.start(
        "result",
        s.path("freeze"),
        s.R / "review.py",
        s.R / "emit.py",
        s.R / "grade.py",
        h.path("review"),
        h.R / "score.py",
        h.R / "turns.py",
        h.S / "history.py",
        h.V / "ink.py",
    )
    frozen = s.read("freeze", pin)
    rows = list(outcomes(frozen))
    result = {k: summary([x for x in rows if x["panel"] == k]) for k in s.PANELS}
    chosen = decision(result)
    print(chosen["checks"], chosen["selected"], flush=True)
    s.end(
        "result",
        t,
        b,
        freeze=pin,
        grades=c.rows(GRADES, rows),
        panels=result,
        decision=chosen,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
