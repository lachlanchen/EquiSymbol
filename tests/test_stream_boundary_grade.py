from research.grade_stream_boundaries import ARMS, SECTIONS, combine, decide, Q, FULL
from research.emit_stream_boundaries import INTERVENTIONS


def fake():
    out = []
    for route in SECTIONS:
        for j in range(100):
            s = {}
            for k in ARMS:
                val = k != "varied"
                s[k] = {"title": val, "entry": val and route != "absent", "returned": route != "absent"}
                if route in FULL:
                    s[k].update(main=True, grounded=True)
                if route in Q:
                    s[k].update(exact=val)
            if route in Q:
                for k in INTERVENTIONS:
                    s[k] = dict(exact=k != "donor")
            tag = dict(route=route, ordinal=j, group=str(j), language="zh" if j % 2 else "en")
            out.append(dict(tag=tag, collection="lex", prompt=False, scores=s))
    return out


def test_pair_differences_and_extra_wrong_pages():
    rows = fake()
    scores = combine(rows)
    assert scores["quotation"]["all"]["exact"]["hits"]["donor"] == 0
    assert decide(scores)["quotation"]["passed"]
    assert decide(scores)["visual"]["passed"]
    assert not decide(scores)["conditioning"]["passed"]
    for row in rows:
        if row["tag"]["route"] == "absent" and row["tag"]["ordinal"] < 6:
            row["scores"]["boundary"]["returned"] = True
        if row["tag"]["route"] == "word-zh" and row["tag"]["ordinal"] < 2:
            row["scores"]["boundary"]["title"] = False
    s = combine(rows)
    assert not decide(s)["visual"]["checks"]["absent"]
    assert s["word"]["all"]["title"]["hits"]["boundary"] == 98
    assert s["word"]["all"]["fraction"]["hits"]["boundary"] == 99
    assert s["word"]["all"]["fraction"]["contrasts"]["conditioning"]["gain"] == 2
