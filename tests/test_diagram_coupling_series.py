from types import SimpleNamespace
import pytest
from research.diagram_coupling import series as t
from equisymbol.visual_dialogue import diagram_coupling as d


def fixtures(system):
    proto = dict(
        source="raw",
        question="q",
        packets=[dict(stream=i, png=i, glyphs=i) for i in range(4)],
    )
    rows = [
        dict(rgb=rgb, donor=j, row=i, **proto)
        for i, (rgb, j) in enumerate(zip("aabc", [2, 2, 3, 0]))
    ]
    meetings = t.schedule(rows, system)
    calls = []
    for rgb, items in meetings:
        for i, batch in items:
            obs = []
            for view in batch:
                tag = (
                    i
                    if view in t.PAIR
                    else (d.TOGETHER if view.startswith("t") else d.CROSSED)[
                        int(view[1])
                    ].tag[i]
                )
                obs.append(dict(utilities=[int(k == tag) for k in range(4)]))
            calls.append(dict(rgb=rgb, row=i, views=batch, measurements=obs))
    return rows, calls


@pytest.mark.parametrize("system", ["ink", "original"])
def test_emit(system):
    code = d.Code(
        SimpleNamespace(encode=lambda s, add_special_tokens: [32 + d.ALPHABET.index(s)])
    )
    rows, calls = fixtures(system)
    out = list(t.records(calls, rows, system, code))
    assert t.check_rows(rows) == [0, 2, 3]
    assert len(out) == 4
    assert all(len(x["measure"]) == (12 if system == "ink" else 2) for x in out)
    for i, result in enumerate(out):
        for record in result["arms"].values():
            assert record["index"] == record["stream"] == i
    with pytest.raises(ValueError):
        list(t.records(calls + calls, rows, system, code))
    with pytest.raises(AssertionError):
        list(t.records(calls[1:], rows, system, code))
    calls[0]["rgb"] = "b"
    with pytest.raises(AssertionError):
        list(t.records(calls, rows, system, code))
