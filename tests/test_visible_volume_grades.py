import pytest


def test_held_grades_on_synthetic_replies():
    from research.visible_volume import check, grade, study, answer
    from equisymbol.day import desk
    from radial.stream_folio import png
    from PIL import Image

    image = png(Image.new("RGB", (100, 100), "white"))
    payload = answer.prompt(image, "Which?")
    mode, q, ink, history = desk.request(payload)
    assert q.endswith("Which?") and mode == "ask" and image == ink and history == []
    rows = []
    for row in range(112):
        items = {}
        for j, k in enumerate(study.METHODS):
            right = (row + j) % 4 == 0
            items[k] = dict(
                one=right,
                five=k == "match" or right,
                complete=True,
                exact=right,
                joint=right,
            )
        rows.append(dict(row=row, group=row % 64, items=items, browser=row < 110))
    report = grade.totals(rows)
    stats = grade.paired(rows)
    result = dict(
        intervals=stats,
        all=report,
        browser=grade.totals(rows[:110]),
        beyond=grade.totals(rows[110:]),
        decision=grade.decide(report, stats),
    )
    check.check(rows, result)
    assert not result["decision"]["suggest"]
    result["intervals"]["bm25_five"]["gain"] += 1
    with pytest.raises(AssertionError):
        check.check(rows, result)
