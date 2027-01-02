"""Paired intervals, box fidelity, word normalization and retention criteria."""

from research.reading_marks import grade, check


def test_clusters_and_counts():
    items = []
    for j in range(6):
        hits = []
        for n in range(4):
            hits.append(
                {k: [int((i + n + j) % 3 != 1)] * 2 for i, k in enumerate(grade.ARMS)}
            )
        items.append(dict(family=str(j // 2), hits=hits, status=["answered"] * 4))
    x = grade.summarize(items)
    assert x["linked"] == 3 and x["n"] == 6
    for k in grade.ARMS:
        assert x["arms"][k]["all4"] == 0 and x["arms"][k]["all"] == 16
        assert x["arms"][k]["drawing"] == 8 and x["arms"][k]["words"] == 8
    coeff = {k: [z[k][0] for v in items for z in v["hits"]] for k in grade.ARMS}
    replay = check.intervals(
        [r["family"] for r in items], coeff, grade.intervals(items)
    )
    assert replay["intervals"] == 20


def test_eligibility():
    doc = dict(arms=dict(mixed=dict(words=338, drawing=512), change=dict(drawing=545)))
    contrasts = {k: dict(all4=dict(lower=0.001)) for k in grade.ARMS[1:]}
    records = {
        k: dict(verified=1298, answered=1298) for k in ("words", "prior", "mixed")
    }
    assert all(grade.criteria(doc, contrasts, records).values())
    doc["arms"]["mixed"]["drawing"] -= 1
    contrasts["words"]["all4"]["lower"] = 0.0
    records["prior"]["verified"] -= 1
    gate = grade.criteria(doc, contrasts, records)
    assert not gate["words"] and not gate["retained"] and not gate["verified"]


def test_miss_drawing_and_words():
    a = dict(interval=dict(start=3, stop=4), text="\ufffc", status="answered")
    y = dict(answer="98", ink=[1])
    p = dict(positions=[1, 3], boxes=[0, 1])
    assert check.test_hit(a, p, y, True) == [1, 1]
    a["interval"]["start"] = 1
    a["interval"]["stop"] = 2
    assert check.test_hit(a, p, y, True) == [0, 0]
    a["text"] = "９ ８"
    assert check.test_hit(a, p, y, False) == [1, 0]
