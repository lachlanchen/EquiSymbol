"""Location and bootstrap checks from fixtures with no publisher answers."""

from pathlib import Path
import pytest
from research.paper_on_desk import inputs as p, grade as g, mapping as m, verify as v

PHRASE = "This is an original printed passage on a small test page."


def test_whole_quotation_exclusive():
    text = m.reduce_text(PHRASE)
    source = m.Plane(1, text, [(i * 1024, 100) for i in range(len(text))])
    region = dict(
        field=0, page=1, error=None, rectangle=[0, 0, (len(text) + 1) // 2, 1]
    )
    matched = m.locate(PHRASE, [source])
    assert m.supported(matched, [region]) == [0]
    assert (
        m.supported(matched, [region | dict(rectangle=[0, 0, (len(text) - 1) // 2, 1])])
        == []
    )
    assert m.locate(PHRASE, [source, source])["status"] == "ambiguous"
    assert m.locate("a" * 20, [m.Plane(1, "a" * 21, [])])["status"] == "ambiguous"
    assert m.locate("yes", [source])["status"] == "short"
    assert m.locate("none" * 10, [source])["status"] == "absent"
    assert (
        m.locate(PHRASE, [m.Plane(1, text, [None] * len(text))])["status"]
        == "coordinates"
    )


def test_coord(tmp_path: Path):
    fitz = pytest.importorskip("fitz")
    with fitz.open() as doc:
        page = doc.new_page(width=400, height=200)
        page.insert_text((30, 60), PHRASE, fontsize=10)
        doc.save(tmp_path / "test.pdf")
    planes = list(
        m.index(tmp_path / "test.pdf", [dict(page=1, width=1000, height=500)])
    )
    evidence = {"answer": {"evidence": [PHRASE], "yes_no": True}}
    regions = [dict(field=0, page=1, error=None, rectangle=[40, 100, 940, 170])]
    annotation = g.annotation(evidence, planes, regions)
    assert annotation["pages"] == [1] and annotation["sites"] == [0]
    assert v.verify_map(PHRASE, annotation["audit"][0], [vars(planes[0])], regions) == (
        [1],
        [0],
    )


def test_expand():
    text = "Å e\u0301 ﬀ"
    result, held = m.projected(list(text))
    assert result == "åéff" and held == [0, 2, 5, 5]
    assert v.normalized(text) == result


def test_rotate():
    ask = [{"body": s} for s in ["Name", "   NAME", "Next"]]
    assert [p.partner(i, ask) for i in range(3)] == [2, 2, 0]
    assert p.partner(1, ask[:2]) is None


def test_separate_criteria():
    view = dict(regions=[dict(page=i) for i in (1, 1, 2, 3, 4, 5)])
    answer = [
        dict(sites=[5], pages=[5], target="yes", valid=True),
        dict(sites=[], pages=[], target="no", valid=True),
    ]
    measured = g.route(
        view,
        ([0, 1, 2, 3, 4, 5], {"source": "learned", "proposed": {"text": "yes"}}),
        answer,
    )
    assert measured["page5"] == 1 and measured["hit5"] == 0 and measured["exact"] == 1
    measured = g.route(
        view, ([5], {"source": "learned", "proposed": {"text": "no"}}), answer
    )
    assert (
        measured["hit1"] == 1
        and measured["exact"] == 1
        and measured["joint_exact"] == 0
    )


def test_nested_stats():
    def score(win):
        return dict.fromkeys(g.SCORES, win)

    rows = []
    for group, values in (("a", [0, 1, 1]), ("b", [0])):
        for correct in values:
            row = dict(
                id=group,
                available=True,
                mapped=True,
                reachable=True,
                segmented=score(correct),
                annotation=[],
            )
            row["methods"] = {
                "match": score(correct),
                "bm25": score(0),
                "exchanged": score(0),
            }
            rows.append(row)
    report = g.summary(rows)
    assert abs(report["paired"]["bm25"]["hit1"]["delta"] - 1 / 3) < 1e-15
    assert report["reports"]["all"]["methods"]["match"]["pooled"]["hit1"] == 0.5
    assert v.intervals(report["paired"], rows)[1] < 1e-14
    assert not report["decision"]["qualified"]
