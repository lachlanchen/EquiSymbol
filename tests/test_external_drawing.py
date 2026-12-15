"""The overlap screen is exact at a 64-cell boundary across all phases."""

from research import reserve_external_drawing as data


def test_all_phases():
    t = "".join(chr(0x4E00 + i) for i in range(174))
    for n in range(33):
        assert data.screen([t], ["a" * 31 + t[n : n + 64] + "b"]) == {0}
        assert not data.screen([t], ["a" * 31 + t[n : n + 63] + "b"])
    assert data.screen([t[:35]], ["aaa" + t[:35]]) == {0}


def test_whole_extractive_addresses():
    page = "Seven, eight and eight."

    def item(*addresses):
        return {"answers": [dict(answer_start=pos, text=text) for pos, text in addresses]}

    assert data.site(page, item((0, "Seven"))) == (0, 5)
    assert data.site(page, item((7, "eight"))) is None
    assert data.site(page, item((0, "Seven"), (7, "eight"))) is None
    assert data.site(page, item((1, "Seven"))) is None
    assert data.site(page, item((0, "Seven")) | {"is_impossible": True}) is None


def test_rotation():
    for t in range(4):
        output, sites = data.prev.revised(
            list(range(17)), [(2, 3), (13, 16), (5, 6), (9, 12)], "four", t, list(range(101, 109))
        )
        assert [output[lft] for lft, right in sorted(sites)] == [101 + (t + i) % 4 for i in range(4)]
        assert len(output) == 13
