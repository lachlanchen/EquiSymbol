import math
import hashlib
import json
import numpy as np
import pytest
from equisymbol import ILM, Glyph, Folio
from radial.ilm import neighbourhood as area


def test_all_inputs_against_literal_counts():
    q = "aaaa caba cabcabx"
    page = ["aba", "a", "acb " * 4, q[:-1], q[-1] + "z", q.upper()]
    got = area.features(q, page)
    np.testing.assert_allclose(got[:, :6], area.layout(np.array(list(map(len, page)))))
    assert got.shape == (6, 70)
    for i, w in enumerate(area.WIDTHS):
        ask = [q[j : j + w] for j in range(len(q) - w + 1)]
        h = (len(ask) + 1) // 2
        for j, s in enumerate(page):
            hits = [u in s for u in ask]
            counts = [sum(u in a for a in page) for u in ask]
            expect = [
                sum(hits) / len(ask),
                sum(s[offset : offset + w] in q for offset in range(len(s) - w + 1))
                / max(1, len(s) - w + 1),
                sum(hit * math.log((len(page) + 1) / (c + 1)) for hit, c in zip(hits, counts))
                / len(hits),
                sum(hit and c == 1 for hit, c in zip(hits, counts)) / len(hits),
                sum(hits[:h]) / h,
                sum(hits[-h:]) / h,
                hits[0],
                hits[-1],
            ]
            np.testing.assert_allclose(got[j, 6 + i * 8 : 14 + i * 8], expect)
    assert not area.features((None,) * 5, page)[:, 6:].any()
    split = area.features("abcd", ["ab", "cd"])
    assert not split[:, 6 + 16 :].any()
    np.testing.assert_array_equal(area.features(q, page[::-1])[::-1, 6:], got[:, 6:])


def test_blind_read_and_replay():
    m = ILM()
    a, b, c = [Glyph(1, 1, bytes([123, 6, 2, i]), text="Z") for i in (20, 30, 40)]
    p = Folio((b, a, c) * 50 + (a, b, c) * 50)
    q = Folio((a, b, c))
    weight = np.zeros(70)
    weight[22] = 1.0
    r = area.Ranker("ordered", tuple(weight))
    view = area.RegionPage(m, p, [(0, 150), (150, 300)], r)
    scores = view.rank(q)
    assert scores.scores == (0, 1)
    first = scores.reply(view.tape)
    assert first == view.read(q) and first.origin[0]["position"] == 150
    assert scores.reply(view.tape, 1).origin[0]["position"] == 0
    assert all(x.text is None for x in first.visual.cells) and first.projection.text is None
    assert first.visual.cells[0].rgba == a.rgba
    with pytest.raises(ValueError):
        scores.reply(view.tape.replace(0, c))
    with pytest.raises(ValueError):
        scores.reply(view.tape, 2)
    with pytest.raises(ValueError):
        area.RegionPage(m, p, [(0, 160), (150, 300)], r)
    assert area.RegionPage(m, p, [(150, 300), (0, 150)], r).rank(q).order == (0, 1)


def test_invalid_and_degenerate():
    for q, regions in (("", ["ab"]), ("a" * 577, ["abc"]), ("a", []), ("a", [""]), ("a", ["x" * 16369])):
        with pytest.raises(ValueError):
            area.features(q, regions)
    with pytest.raises(ValueError):
        area.Ranker("layout", tuple([np.nan] * 6))
    with pytest.raises(ValueError):
        area.Ranker("single", (0,) * 6)
    assert area.features("a", ["a"]).shape == (1, 70)
    a = area.Ranker("single", (0,) * 14)
    with pytest.raises(ValueError):
        a.predict(np.zeros((1, 15)))
    with pytest.raises(ValueError):
        a.predict(np.full((3, 14), np.inf))


def test_installable(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(
        json.dumps(
            {
                "schema": "ilm.region.equality.1",
                "models": {
                    "single": {"columns": area.columns("single"), "coefficient": list(range(14))}
                },
            }
        )
    )
    p = hashlib.sha256(f.read_bytes()).hexdigest()
    r = area.Ranker.load(f, p, mode="single")
    assert list(r.predict(np.ones((2, 70)))) == [91, 91]
    f.write_text("{}")
    with pytest.raises(ValueError):
        area.Ranker.load(f, p, mode="single")
