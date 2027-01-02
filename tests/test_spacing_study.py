"""Paired comparison, missing fields and independently reconstructed donors."""

from collections import defaultdict
import pytest
from research.reading_spaces import grade as g, check, reopen, replies, reserve


def pictures():
    pool = []
    for i in range(7):
        rows = [("typed", "")] + [(m, f) for m in check.CAMERAS for f in replies.FACE]
        for m, f in rows:
            key = f"{i} {f} {m}"
            pool.append(
                dict(
                    mode=m,
                    face=f,
                    rank=i,
                    lang=check.LANG[i % 3],
                    p=key + " p",
                    q=key + " q",
                )
            )
    return pool


def test_every_field_and_control():
    pool = pictures()
    lookup = {(r["rank"], r["mode"], r["face"]): r for r in pool}
    refs = [dict(rank=r["rank"], lang=r["lang"]) for r in pool if r["mode"] == "typed"]
    calls = list(replies.schedule(pool))
    assert calls == list(reopen.roster(refs, lookup))
    assert len(calls) == 7 * 9
    for r in calls:
        if r["mode"] == "displaced":
            assert r["p"].endswith("gaps p") and r["source"] != r["rank"]
            assert r["q"] == f"{r['rank']} {r['face']} gaps q"
    for corrupt in (pool[:-1], pool + pool[-1:]):
        with pytest.raises(ValueError):
            list(replies.schedule(corrupt))


def comparisons(n):
    out = {}
    for i in range(n):
        for m in g.MODES:
            for j, face in enumerate(("",) if m == "typed" else g.FACES):
                success = int(
                    (i + j) % 6
                    < {"typed": 5, "parts": 2, "peak": 3, "gaps": 4, "displaced": 0}[m]
                )
                qa = dict(
                    exact=success,
                    f1=float(success) + (1 - success) / (3 + i),
                    located=success * int(i % 7 != 1),
                )
                camera = None
                if m in check.CAMERAS:
                    camera = dict(
                        p=dict(chars=3 + i, edits=check.CAMERAS[::-1].index(m) + j),
                        q=dict(chars=8, edits=1),
                    )
                out[i, m, face] = dict(
                    rank=i, title=i, camera=camera, qa=qa, mode=m, face=face
                )
    return list(out.values())


@pytest.mark.parametrize("n", [7, 96])
def test_thresholds_and_resampling(n):
    data = comparisons(n)
    report = {lang: g.study(data) for lang in check.LANG}
    decision = g.decide(report, n >= 96)
    assert all(v == (n >= 96) for v in decision.values())
    doc = dict(report=report, decision=decision)
    by_title = defaultdict(dict)
    for row in data:
        r = row["qa"].copy()
        if row["camera"]:
            r.update(g.first.totals(row["camera"].values()))
        by_title[row["title"]][row["mode"], row["face"]] = r
    assert check.calculate({k: by_title for k in check.LANG}, doc)[1] == 39
    with pytest.raises(AssertionError):
        g.study(data[:-1])


def test_separate_spaces():
    exact = g.edits("ó ü ả", "óüả")
    assert exact["missed"] == 2 and exact["edits"] == 2
    assert exact["collapsed"] == 0 and exact["same"] == 3
    blank = g.edits("ab cd", None)
    assert blank["missing"] and blank["collapsed"] == 4 and blank["missed"] == 1


def test_training_and_earlier_titles_excluded():
    valid = set("abc ")
    entries = [
        dict(
            title=x,
            paragraphs=[
                dict(
                    context=x,
                    qas=[dict(question="a", id=str(i), answers=[dict(text="b")])],
                )
            ],
        )
        for i, x in enumerate("abc")
    ]

    class Reject:
        def __init__(self, forbidden=""):
            self.forbidden = forbidden

        def bad_field(self, t):
            return t == reserve.r.corpus.signature(self.forbidden)

    rows, refs, meta = reserve.choose(
        entries,
        "es",
        valid,
        [Reject(), Reject()],
        Reject("b"),
        {reserve.c.digest(reserve.r.corpus.signature("a"))},
        set(),
    )
    assert [z["p"] for z in rows] == ["c"]
    assert len(refs) == meta["counts"]["selected"] == 1
    rows, *_ = reserve.choose(
        entries,
        "es",
        valid,
        [Reject(), Reject()],
        Reject("b"),
        {reserve.c.digest(reserve.r.corpus.signature("a"))},
        {"2"},
    )
    assert not rows
