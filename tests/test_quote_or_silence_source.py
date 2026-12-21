import numpy as np
import pytest
from research.quote_or_silence import source as s


def test_lines_no_change_and_exact_line_offsets():
    a = s.Lines()
    b = s.printer.Typesetter("zh")
    sentence = "湖边的第二次测量显示样品原本有三种颜色。" * 4
    for p in (sentence, "水墨图"):
        assert a.print(p)[0].tobytes() == b.print(p)[0].tobytes()
    text = sentence + "\n\n水"
    page, entries = a.print(text)
    assert len(entries) == len(text)
    assert "".join(a.lines(text)) == text
    assert entries[-1].visible and not entries[-2].visible and not entries[-3].visible
    assert entries[-1].center[1] - entries[-4].center[1] == 2 * s.printer.GAP
    assert page.width == 1068


def test_schedule():
    x = np.array(
        [
            (i, j, k, 20 + n)
            for i in [0, 1]
            for j in [0, 1]
            for k in [0, 1]
            for n in range(7)
        ]
    )
    for arm in s.ARMS:
        order, stats = s.schedule(x, arm, requests=(64, 32))
        assert order.shape == (3, 32)
        assert (x[order, 0] == 1).sum() == 32
        assert x[order, 1].sum() == 48
        assert (x[order, 2].sum() == 0) == (arm == "separated")
        assert stats["en_positive"]["presentations"] == 32
    with pytest.raises(ValueError):
        s.schedule(x[x[:, 2] > 0], "separated")


def test_panel():
    records = [
        (k, f"{k}/{g}", f"{k}/{g}/{j}", j % 2 == 0)
        for k in (*s.GROUPS, "squad")
        for g in range(72)
        for j in range(5)
    ]
    a = s.select(records)
    assert a == s.select(reversed(records))
    assert len(a) == 256 and len({r["page"] for r in a}) == 128
    for g in {r["page"] for r in a}:
        assert {int(r["id"][-1]) % 2 for r in a if r["page"] == g} == {0, 1}
    assert sum(r["domain"] == "creative" for r in a) == 44
    assert len(s.select([r for r in records if r[0] != "news"])) == 256
