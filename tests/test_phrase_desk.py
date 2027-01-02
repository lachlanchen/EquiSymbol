"""A tiny row with a forced boundary, and a browser whose labels match the model."""

from types import SimpleNamespace
import numpy as np
import pytest
from equisymbol.phrase_ink import desk, runtime, write


def test_competing_runs_and_common_first_mark():
    ink = SimpleNamespace(
        packet=lambda steps: tuple(steps),
        display=lambda steps: "".join(map(str, steps)),
    )
    b = write.Branches(((), (2,), (3,), (3, 4), (2, 3, 4)))
    logs = np.log([1.0, 8.0, 6.0, 5.0, 45.0])
    for mode, winner in [("mark", 2), ("run", 1)]:
        i, j, p, _ = b.decide(logs, 2, mode)
        assert (i, j) == (winner, 1)
        opts = runtime.shortlist(b, ink, logs, 2, i, j, p)
        values = {z["run"]: z for z in opts}
        assert opts[0]["id"] == winner
        assert "234" not in values
        assert values["3"]["first"] == pytest.approx(11 / 20)
        assert values["34"]["first"] == pytest.approx(11 / 20)
        assert values["3"]["mass"] == pytest.approx(6 / 20)
        assert values[""]["mass"] == pytest.approx(1 / 20)


def test_edit_requires_an_address_and_verified_prefix():
    sha = "b" * 64
    ink = SimpleNamespace(chinese=tuple, packet=lambda x: x)
    assert desk.enter("24.7532-4e59." + sha, ink) == (24, ("甲", "乙"), sha)
    for bad in ("24.110000.", "-1.1.", "24.x.", "24."):
        with pytest.raises(ValueError):
            desk.enter(bad + sha, ink)
    with pytest.raises(ValueError):
        desk.enter("24.4e59." + sha[:-1], ink)


def test_service_exposes_run_choices_and_uses_paired_input():
    js = desk.assemble()
    assert js.count(b"function draw(") == js.count(b"function drawBase(") == 1
    assert js.count(b"X-Ink-Run") == 1
    assert b"result.source.packet" in js and b"X-Written-Mark" not in js
    assert b"source_share" not in js


def test_reentry_checks_all_boundaries():
    class Alphabet:
        paths = ((), (2,), (3,), (2, 3))

        def recover(self, ink, packet, widths):
            assert packet == b"x"
            if widths == [2]:
                return [3]
            if widths == [1, 1]:
                return [1, 2]
            raise ValueError()

    model = runtime.Engine(SimpleNamespace(ink=None), Alphabet(), None)

    def check(body):
        return model.recover(
            b"x",
            dict(
                output_sha256=runtime.sha256(b"x").hexdigest(),
                glyphs=2,
                runs=[dict(start=lo, end=hi, written=k) for lo, hi, k in body],
            ),
        )

    assert check([(0, 2, 3)]) == [3]
    assert check([(0, 1, 1), (1, 2, 2)]) == [1, 2]
    for invalid in ([(1, 3, 3)], [(0, 2, 2)], [(0, 1, 1), (2, 3, 2)], []):
        with pytest.raises(ValueError):
            check(invalid)
