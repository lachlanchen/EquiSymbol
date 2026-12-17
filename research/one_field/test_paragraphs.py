"""Layout errors must survive all the way to the printed-page score."""

from hashlib import sha256

import pytest

from . import paragraphs as p


def fixture(nominee="next"):
    docs = []
    photos = []
    for key, n in p.printing.r.MIN.items():
        for _ in range(n):
            i = len(docs)
            docs.append(dict(key=key, id=i, questions=["How many?", "Which?"]))
            photos.append(
                dict(id=i, **{v: sha256(f"{v}:{i}".encode()).hexdigest() for v in p.printing.r.VIEWS})
            )
    rows = list(p.printing.work(docs, photos, p.printing.selection.NOMINEE))
    assert len(rows) == len(docs) * 8
    cases = []
    for meta, prompt in p.release_cases(rows, docs):
        assert prompt == docs[meta["ordinal"]]["questions"][meta["slot"]]
        assert "camera" not in meta
        good = dict(camera="lines", status="ok", logit=0.0, text="answer", original="1", visual="2")
        wrong = dict(camera="scan", status="blank", logit=-1.0, text=None, original=None, visual=None)
        bad = meta["ordinal"] == 0
        ans = dict(auto=wrong, prescribed=good) if bad else dict(auto=good)
        arms = p.c.ORDER if meta["condition"] == "aligned" else {"aligned", nominee}
        cases.append(meta | dict(outputs={m: ans.copy() for m in arms}))
    timing = [
        dict(
            sweep=s,
            index=i,
            format=cases[i]["format"],
            reply=cases[i]["outputs"]["aligned"]["auto"].copy(),
        )
        for s, i in p.printing.q.sweeps(cases)
    ]
    return docs, rows, cases, timing


@pytest.mark.parametrize("nominee", p.c.ORDER)
def test_keep_misroutes(nominee):
    docs, _, cases, times = fixture(nominee)
    c = p.counts(cases, times, nominee)
    assert c["timed"] == 768 and c["matches"]["identical"] == 768
    assert all(d == dict(n=len(docs), lines=len(docs) - 1) for d in c["routes"].values())
    assert c["answered"]["aligned-aligned"] == 4 * (len(docs) - 1)
    assert c["additional"]["aligned-erased"] == 4
    assert len(c["answered"]) == 3 + len({"aligned", nominee})
    times[4]["reply"]["text"] = "other"
    assert p.counts(cases, times, nominee)["matches"]["text"] == 767


def test_order_and_branch_authentication():
    docs, rows, cases, times = fixture()
    docs[0]["questions"].reverse()
    with pytest.raises(AssertionError):
        list(p.release_cases(rows, docs))
    with pytest.raises(AssertionError):
        p.counts(cases, times[::-1], "next")
    del cases[0]["outputs"]["aligned"]["prescribed"]
    with pytest.raises(AssertionError):
        p.counts(cases, times, "next")
