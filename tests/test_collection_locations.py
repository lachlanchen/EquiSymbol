"""Only local fixtures. No questions or labels from the study."""

from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from research.reading_across_pages import addresses as a


def entry():
    return dict(
        context=dict(
            title=["Red", "Blue", "Green"],
            sentences=[["Blue", " bus."], ["North ", "road."], ["Red."]],
        ),
        supporting_facts=dict(title=["Blue", "Red"], sent_id=[1, 0]),
    )


def test_header_and_unsupported_duplicate():
    pair, facts, bad, bank = a.reference(entry())
    assert pair == [0, 1] and not bad
    assert facts == {(1, 11, 16), (0, 4, 8)}

    def test(article, x, y, title):
        resp = dict(
            address=dict(article=article, start=x, stop=y), text=title, chosen=[0, 1]
        )
        r = a.assign(resp, title, bank, pair, facts, None, "linked")
        return r["joint"], r["located"], r["support"], r["grounded"]

    assert test(1, 0, 4, "blue") == (1, 1, 0, 0)
    assert test(1, 5, 10, "blue") == (1, 0, 0, 0)
    assert test(0, 4, 8, "blue") == (1, 1, 1, 1)
    assert test(1, 10, 16, "ROAD") == (1, 1, 1, 1)
    assert test(1, 5, 16, "north road") == (1, 1, 0, 0)
    row = entry()
    row["context"]["title"][-1] = "Blue"
    pair, facts, bad, _ = a.reference(row)
    assert pair is None and facts == {(0, 4, 8)} and bad == 1


def test_union_threshold_and_gap():
    ink = np.array([[10, 20, 30, 40]], dtype=np.uint8)
    layout = ((1, 13), {i: (j, 0, ink) for i, j in [(0, 0), (2, 4), (3, 9)]})
    left = (0, 0, 2, 1)
    right = (3, 0, 4, 1)
    assert a.print_span(layout, [left, left]) is None
    assert a.print_span(layout, [None, left, right]) == (0, 1)
    assert a.print_span(layout, [left, right, (9, 0, 13, 1)]) is None
    assert a.print_span(layout, [(0, 0, 13, 1)]) == (0, 4)
    assert a.print_span(layout, [(0, 0, 1, 1), right]) == (0, 1)
    with pytest.raises(AssertionError):
        a.print_span(layout, [(-1, 0, 2, 1)])


def test_real_press_different_document():
    p = a.paper.Press()
    title = "Timetable"
    body = ["Train 7. ", "A bus to 赤."]
    blob, _ = p.article(title, "".join(body))
    geo = a.geometry(p, title, body, blob)
    assert a.print_span(geo, [(0, 0, geo[0][1], 68)]) == (0, len(title))
    src = Image.open(BytesIO(blob))
    src.putpixel((0, 0), 0)
    changed = BytesIO()
    src.save(changed, format="PNG")
    with pytest.raises(AssertionError, match="changed"):
        a.geometry(p, title, body, changed.getvalue())


def test_projection_and_position_are_separate():
    pair, facts, _, bank = a.reference(entry())
    out = dict(address=dict(article=1, start=11, stop=16), text="wood", chosen=[0, 1])
    v = a.assign(out, "road", bank, pair, facts, None, "linked")
    assert v["original"] == 1 and v["located"] == 0 and v["cited"] == 1
    assert v["support"] == 0
    assert a.answers("The day!", "day") == (1, 1.0)
    assert a.answers("yes", "yes or no") == (0, 0.0)
    assert a.answers(None, "the") == (0, 0.0)
    assert a.answers("the", "the") == (1, 0.0)
    assert a.answers("1 am", "1 1 am") == (0, 0.8)


def test_paired_draws_and_digest_guards():
    docs = [dict(scores={k: dict(support=int(k == "linked")) for k in a.MODES})] * 4
    out = a.gaps(docs, 200)
    for arm in ("individual", "all"):
        assert out[arm] == dict(delta=1.0, ci=[1.0, 1.0], wins=4, losses=0)
    with pytest.raises(ValueError):
        a.authenticate("", "x")
