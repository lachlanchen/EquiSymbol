"""Use artificial articles only. Check that a tied comparison cannot win."""

from itertools import product
from types import SimpleNamespace
import pytest
import torch

from research.whole_passage import grade, engine, train


def fake(counts):
    books = ["one"] * 38 + ["two"] * 58
    cells = {}
    for a in ("mean", "tilt", "plane"):
        for m in ("normal", "no_question", "no_passage"):
            for i, q, f in product(
                range(96 if m == "normal" else 64), range(2), grade.LAYOUTS
            ):
                r = dict(
                    clear=True,
                    steps=2,
                    large=False,
                    stopped=True,
                    cap=False,
                    fragment=False,
                    extra=False,
                    response="甲",
                    exact=m == "normal" and i < counts[a],
                )
                cells[a, m, i, q, f] = r
    return books, cells


def test_require_both_questions_and_both_faces():
    books, cells = fake(dict(mean=40, tilt=40, plane=20))
    cells["tilt", "normal", 0, 1, "proportional"]["exact"] = False
    d = grade.analysis(books, cells)
    assert d["results"]["tilt"]["normal"]["counts"] == dict(
        fixed_cells=80,
        proportional=79,
        grid_pair=40,
        proportional_pair=39,
        both_prints=79,
        passage=39,
    )
    assert d["decision"]["local"] == "mean"
    assert d["comparisons"]["tilt-mean"]["passage"]["negative"] == 1
    assert d["comparisons"]["tilt-mean"]["passage"]["positive"] == 0
    assert not d["decision"]["passed"]


def test_primary_separate_from_use_decision():
    books, cells = fake(dict(mean=16, tilt=50, plane=16))
    # Allowed to answer exactly 1/8 on the erased view. One extra blocks release.
    for i in range(8):
        for j in (0, 1):
            cells["tilt", "no_question", i, j, "fixed_cells"]["exact"] = True
    decision = grade.analysis(books, cells)["decision"]
    assert decision["passed"] and decision["local"] == "tilt"
    cells["tilt", "no_question", 8, 0, "fixed_cells"]["exact"] = True
    decision = grade.analysis(books, cells)["decision"]
    assert decision["passed"] and decision["local"] == "plane"


def test_schedule_and_resume(monkeypatch, tmp_path):
    assert list(map(len, engine.plan([1] * 19))) == [8, 8, 3]
    items = [dict(id=str(i), i=i) for i in range(91)]
    assert sorted(row["i"] for batch in engine.plan(items) for row in batch) == list(
        range(91)
    )
    monkeypatch.setattr(train.s, "W", tmp_path)
    monkeypatch.setattr(train, "RECOVERY", tmp_path / "interrupt")
    a = engine.fresh(torch.device("cpu"))
    for i, (model, opt) in enumerate(a.values()):
        (sum(p.sum() for p in model.parameters()) * (i + 1)).backward()
        opt.step()
    saved = train.l.identities(a)
    train.persist("key", a, list(range(64)), [dict(begin=0)])
    b = engine.fresh(torch.device("cpu"))
    with pytest.raises(ValueError):
        train.restore("different", b, 128)
    rows, attempts = train.restore("key", b, 128)
    assert (
        train.l.identities(b) == saved
        and attempts == [dict(begin=0)]
        and len(rows) == 64
    )
    for model, opt in [*a.values(), *b.values()]:
        opt.zero_grad(set_to_none=True)
        sum(p.square().mean() for p in model.parameters()).backward()
        opt.step()
    assert train.l.identities(a) == train.l.identities(b)


def test_legal_independent_gradient(monkeypatch):
    from equisymbol.visual_dialogue import surface

    p = SimpleNamespace(replies=((4, 10, surface.STOPS[0]),) * 2)
    z = torch.randn(
        6, max(surface.STOPS) + 3, generator=torch.Generator().manual_seed(27)
    )
    monkeypatch.setattr(engine.l, "scores", lambda net, page, recompute: z)
    report = engine.independent(None, p)
    assert (
        report["positions"] == 6 and report["checks"]["tilt"]["maximum_weight"] > 1 / 6
    )


def test_independent_stop_and_interval_replay(monkeypatch, tmp_path):
    """Check all 18 intervals, splits by work, short answers and unfinished replies."""
    from research.whole_passage import recount, study as s
    from research.visual_dialogue import common as c

    keys = []
    titles = []
    gold = {}
    n = 96
    for i in range(n):
        title = "a" if i < 35 else "b"
        titles.append(title)
        row = {"article": i + 192, "edition": title, "id": str(i), "addresses": []}
        for j, target in enumerate(("east gate", "west gate")):
            gold[i, j] = {target.replace(" ", "")}
            row["addresses"].append(dict(gold=[dict(text=target)]))
        keys.append(row)
    monkeypatch.setattr(s, "KEYS", tmp_path / "keys.gz")
    monkeypatch.setattr(s, "LEDGER", tmp_path / "ledger.gz")
    monkeypatch.setattr(recount, "references", lambda _: (keys, titles, gold))
    data = dict(passages=n, files={s.KEYS.name: c.rows(s.KEYS, keys)})
    rows = []
    for a, count in zip(("plane", "mean", "tilt"), (6, 30, 43)):
        for m in ("normal", "no_passage", "no_question"):
            for i, q, f in product(
                range(n if m == "normal" else 64), range(2), grade.LAYOUTS
            ):
                text = keys[i]["addresses"][q]["gold"][0]["text"]
                answer = (
                    text
                    if m == "normal" and i < count + q + (f == "proportional")
                    else ("gate", text + " today", "")[i % 3]
                )
                rows.append(
                    dict(
                        arm=a,
                        mode=m,
                        index=i,
                        article=i + 192,
                        id=str(i),
                        edition=titles[i],
                        question=q,
                        layout=f,
                        answer=answer,
                        seconds=0.01,
                        stop="close" if i % 9 else "cap",
                        clear=bool(answer),
                        size=len(answer),
                        steps=2 if i % 9 else 128,
                    )
                )
    seal = dict(
        ledger=c.rows(s.LEDGER, rows),
        records=len(rows),
        passages=n,
        closed=True,
        labels_read=False,
    )
    result = grade.analysis(*grade.evaluate(data, seal))
    assert result["decision"]["local"] == "tilt"
    audit = recount.analysis(data, seal, result)
    assert audit["comparisons"] == 18 and audit["local"] == "tilt"
    result["comparisons"]["tilt-plane"]["passage"]["positive"] += 1
    with pytest.raises(AssertionError):
        recount.analysis(data, seal, result)
    seal["closed"] = False
    with pytest.raises(ValueError):
        grade.evaluate(data, seal)


def test_shared_archive_ordinal_is_not_the_passage_index():
    from research.whole_passage import write

    shape = dict(ids=[8, 9], planes=[dict(rgb="ink")])
    rows = [
        dict(
            index=0,
            id="same",
            task="qa",
            question=q,
            shown="ink",
            variants={"intact": shape},
        )
        for q in (0, 1)
    ]
    seq = [(SimpleNamespace(i=i, key="intact", n=2, limit=128),) for i in range(2)]
    base = SimpleNamespace(seq=seq, turns=rows, prompt=object())
    out = write.Addressed(base)
    assert [(r["row"], r["index"]) for r in out.turns] == [(0, 0), (1, 0)]
    assert out.prompt is base.prompt and all("row" not in r for r in base.turns)
    with pytest.raises(AssertionError):
        write.Addressed(SimpleNamespace(seq=seq[::-1], turns=rows, prompt=object()))
