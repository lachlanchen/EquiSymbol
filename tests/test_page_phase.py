from dataclasses import replace
from itertools import product
import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue.page_phase import VIEWS, project, _axis


def test_axis():
    for n in range(1, 11):
        for seq in product([False, True], repeat=n):
            for shrink, expand in ((True, False), (False, True), (False, False)):
                pairs, length = _axis(seq, 8, shrink, expand)
                assert length % 32 == 0 and pairs[-1][1] < length - 23
                assert all(i in dict(pairs) or not x for i, x in enumerate(seq))
                assert all(u < w and v < z for (u, v), (w, z) in zip(pairs, pairs[1:]))
    for n in (1, 2, 3, 31, 32, 35):
        seq = [True] + [False] * n + [True]
        i, j = _axis(seq, 0, True, False)[0][-1]
        assert i == n + 1 and j == (3 if 3 <= n <= 31 else i)
        assert _axis(seq, 0, False, True)[0][-1][1] == i + (8 if 3 <= n <= 31 else 0)


@pytest.mark.parametrize("mode", VIEWS)
def test_all_modes(mode):
    rng = np.random.default_rng(9)
    for shape in ((1, 1), (9, 13), (257, 498), (32, 1024)):
        shape = (*shape, 3)
        a = np.full(shape, 255, dtype=np.uint8)
        a[1::4, 1::8] = rng.integers(256, size=a[1::4, 1::8].shape, dtype=np.uint8)
        a[1::4, 2::8, 1] = 254
        original = Image.fromarray(a)
        view, reg = project(original, mode)
        assert reg.recover(view).tobytes() == original.tobytes()
        assert (
            np.sort(np.array(view).ravel()[np.array(view).ravel() < 255]).tolist()
            == np.sort(a[a < 255]).tolist()
        )
        if mode in ("patch", "origin", "merge"):
            j = {"origin": 0, "patch": 8, "merge": 16}[mode]
            cut = view.crop((j, j, j + original.width, j + original.height))
            assert cut.tobytes() == original.tobytes()
        with pytest.raises(ValueError):
            replace(reg, columns=(reg.columns[0], *reg.columns)).recover(view)
        with pytest.raises(ValueError):
            replace(reg, source="x").recover(view)
        view.putpixel((view.width - 1, view.height - 1), (255, 254, 255))
        with pytest.raises(ValueError):
            reg.recover(view)


def test_no_lossy_conversion():
    with pytest.raises(ValueError):
        project(Image.new("RGBA", (10, 10)))
    with pytest.raises(ValueError):
        project(Image.new("RGB", (1, 0)))
    with pytest.raises(ValueError):
        project(Image.new("RGB", (10, 10)), "wrong")


def test_paired_scoring():
    from research.page_phase import grade

    rows = []
    for f in grade.LAYOUT:
        for m in grade.METHODS:
            for v in grade.CASES:
                for i, b in product(range(16), "ab"):
                    row = dict(
                        key=f"qa_{i+1:02}_{b}",
                        view=v,
                        unit=i + 1,
                        arm=m,
                        layout=f,
                        complete=m == "flow" and v == "normal",
                        stopped=True,
                        clear=True,
                        seconds=1.0,
                        positions=22,
                        steps=4,
                        size=8,
                        vertical=4,
                        horizontal=2,
                    )
                    rows.append(row)
    counts, decision = grade.summary(rows)
    assert decision and counts["fixed_cells"]["flow"]["both"] == 16
    assert counts["proportional"]["flow"]["ci"] == [1.0, 1.0]
    assert counts["fixed_cells"]["flow"]["starts"]["vertical4"] == 32
    assert counts["fixed_cells"]["flow"]["kept"] == 2
    assert not grade.summary([dict(r, complete=True) for r in rows])[1]
    assert grade.compare_prefix("   这 一行?", "这一段") == 2
    assert grade.compare_prefix("", "列") == 0
