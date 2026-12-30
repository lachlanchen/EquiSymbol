from research.printed_lines import anchors as x, diagnostics as d
from research.paper_on_desk import mapping as g

BASE = "abcdefghijklmnopqrstuvwxyz0123456789"


def sample(value, no=1):
    return g.Plane(no, value, [(i * g.GRID, 11 * g.GRID) for i in range(len(value))])


def test_anchors_and_missing_centers():
    p = sample(BASE)
    a = x.Mapper([p])
    assert a.tolerant(BASE[:19])["status"] == "short"
    record = a.tolerant(BASE[:26] + "!" + BASE[28:])
    assert record["status"] == "located" and len(record["points"]) == 26
    assert a.tolerant(BASE[:21] + "x" * 15)["status"] == "absent"
    assert x.Mapper([p, sample(BASE, 2)]).tolerant(BASE)["status"] == "absent"
    p.centers[:15] = [None] * 15
    assert a.tolerant(BASE)["status"] == "coordinates"
    p.centers[14] = (0, 0)
    assert a.tolerant(BASE)["status"] == "located"
    assert a.tolerant(BASE + BASE)["status"] == "absent"


def test_both_are_required():
    p = sample(BASE)
    m = x.Mapper([p])
    regions = [
        dict(field=0, page=1, error=None, rectangle=(0, 0, 18, 12)),
        dict(field=1, page=1, error=None, rectangle=(0, 0, 17, 12)),
    ]
    ans = dict(answer=dict(yes_no=True, evidence=[BASE]))
    for mode in ("anchor", "strict"):
        accepted = m.annotation(ans, mode, regions)
        assert accepted["pages"] == [1] and accepted["sites"] == [0]
    assert d.written(p, [0, 0, 20, 12]) == BASE[:20]
    assert d.written(p, [0, 0, 19, 12]) is None
    p.centers[:6] = [(n * g.GRID, 2 * g.GRID) for n in range(6)]
    assert d.written(p, [0, 0, 30, 12]) is None
