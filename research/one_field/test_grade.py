"""Test claims against changed answers, wrong locations, missing glyphs and timing mismatches."""

from copy import deepcopy

from . import grade as g, score_paragraphs as p, score_documents as d


def test_measures_distinguish_text_and_pixels():
    page, layout = p.r.printer("en", p.r.VIEWS[0]).print("Two cats run.")
    score = p.evaluate(page, layout, "Two cats run.", [[(4, 8)], [(9, 12)]])
    clipped = []
    for x in layout[4:8]:
        h, w = x.ink.shape
        clipped.append([x.x, x.y, x.x + w, x.y + h])
    out = dict(text="cats", locations=clipped, camera="lines", status="ok")
    assert score(out, 0)["both_criteria"]
    assert not score(out, 1)["exact"]
    changed = out | dict(text=None)
    assert score(changed, 0)["exact"] and not score(changed, 0)["spelling"]
    changed = out | dict(locations=[[0, 0, 0, 0]])
    assert score(changed, 0)["spelling"] and not score(changed, 0)["exact"]
    assert not score(out | dict(status="width"), 0)["spelling"]


def test_preserve_all_repeats_and_capped_answers():
    refs = ("the name",)
    good = dict(text="The name", stop="eos", status="ok")
    assert not d.row_score(good | dict(status="missing"), refs)["exact"]
    capped = good | dict(stop="limit")
    wrong = good | dict(text="off topic")
    report = d.time_pair(
        [dict(reply=r) for r in [good, wrong, wrong]],
        [good, capped, wrong],
        refs,
        {s: {} for s in ["image", "question", "image_stopped"]},
    )["values"]
    assert report["system"]["exact"] == report["stopped"]["exact"] == 1 / 3
    assert report["image"]["exact"] == 2 / 3


def test_claims_separate_masking_from_transfer():
    doc = dict(
        decision=dict(masked_advantage=False, sharing=True, matched=True),
        cost=dict(hundred=True, individual=False),
    )
    lines = dict(decision=dict(sharing=True, matched=True, hundred=True, individual=True))
    old = deepcopy(doc)
    ok = g.decide(doc, lines, 30, 3001, True, True)
    assert old == doc
    assert ok["matched_size"] and ok["matched_time"] and not ok["matched_individual"]
    assert not ok["document_masked_gain"]
    assert not g.decide(doc, lines, 30, 3000, True, True)["below_one_percent"]
    doc["decision"]["matched"] = False
    r = g.decide(doc, lines, 30, 3001, True, True)
    assert r["practical_sharing"] and not r["matched_time"] and not r["matched_size"]


def test_scans_joint_clocks_and_grouping():
    import json

    n = d.d.e.PANELS
    zero = {k: 0 for k in d.earlier.CODES}
    good = {k: 1 for k in d.earlier.CODES}
    rows = []
    serial = []
    powers = [dict(boards=[dict(uuid="board", millijoules=x)]) for x in range(6)]
    for j in range(n):
        raw = dict(
            aligned=good,
            forced_aligned=good,
            spatial=good,
            flat=zero,
            original=zero,
            direct=zero,
            next=zero,
            forced_direct=zero,
            forced_next=zero,
            erased=zero,
            exchange=zero,
        )
        prior = dict(question=zero, image_stopped=good, image=good)
        out = dict(text="real", stop="eos", status="ok")
        timed = d.time_pair([dict(reply=out)] * 3, [out] * 3, ("real",), prior)
        rows.append(dict(document=j, clean=j % 2 == 0, timing=j, scores=raw, timed=timed))
        serial.extend(dict(sweep=v, ns=1) for v in range(3))
    report = dict(
        layout=dict(recognized=12, images=12),
        models=dict(aligned=dict(restore=0.02)),
        cost=dict(allocated=22),
        counts=dict(agreement=dict(answer=len(serial))),
        serial=[powers[:2]] * 3,
    )
    other = dict(
        timing=dict(matches=[{}] * 4, repeatable=True, timed=d.m.latency([[1000] * n] * 3)),
        load=1,
        cost=dict(allocated=200),
        energy=powers,
    )
    data = d.summarize(rows, report, other, serial, draws=12)
    assert data["decision"]["sharing"] and data["decision"]["matched"]
    assert data["cost"]["hundred"] and data["cost"]["individual"]
    assert json.loads(json.dumps(data)) == data


def test_print_books_and_views():
    import json

    rows = []
    for key in p.r.NAMES:
        for i in range(p.r.MIN[key]):
            for view in p.r.VIEWS:
                scores = {}
                for arm in p.ARMS:
                    value = int(arm not in ("erased", "question"))
                    pair = []
                    for slot in (0, 1):
                        item = {k: value for k in p.KEYS}
                        clock = [
                            dict(identical=True, sweep=j, ns=201 if arm == "qwen" else 2, **item)
                            for j in range(3)
                        ]
                        pair.append(dict(slot=slot, **item, timing=clock if i < 16 else []))
                    scores[arm] = pair
                rows.append(dict(id=key + str(i), key=key, format=view, scores=scores, matches=4))
    meters = [dict(boards=[dict(uuid="B", millijoules=i)]) for i in range(3)]
    byview = {k: dict(n=len(rows) // 2, lines=len(rows) // 2) for k in p.r.VIEWS}
    native = dict(
        models=dict(aligned=dict(restore=0)),
        cost=dict(allocated=1),
        counts=dict(routes=byview),
        serial=[dict(format=v, board=meters[1:]) for v in p.r.VIEWS] * 3,
    )
    control = dict(energy=meters, cost=dict(allocated=22), load=1)
    out = p.summarize(rows, native, control, draws=41)
    assert all(out["decision"].values())
    assert json.loads(json.dumps(out)) == out
