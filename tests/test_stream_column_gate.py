from dataclasses import replace
from PIL import Image
import pytest
from radial.stream_column_gate import inspect, measure
from radial.stream_print_columns import Box
from research.check_stream_folio_gate import choose


def text():
    return [
        Box((32 * i, 32 * j, 32 * i + 32, 32 * j + 32), i, 0.875) for i in range(8) for j in range(8)
    ]


def test_score_and_regular_pairs():
    observations = text()
    z = measure(observations)
    assert z.long_columns == 8 and z.regular == 56 and z.strength == 56 * 0.875 / 64
    assert z.permits(z.strength) and not z.permits(None) and not z.permits(0.85)
    assert measure(observations[1:]).strength == 0
    assert measure(observations[::-1]).strength == 0
    missing = [replace(x, confidence=0.2) for x in observations]
    assert measure(missing).strength == pytest.approx(56 * 0.2 / 64)
    assert measure([replace(x, column=0) for x in observations]).strength == 0


def test_size_and_distant_lines():
    score, cells = inspect(None, Image.new("L", (310, 701)))
    assert cells == () and score.votes == 0
    boxes = [
        Box((24 * i, 32 * j, 24 * i + 13, 32 * j + 16), i, 0.999) for i in range(10) for j in range(9)
    ]
    assert measure(boxes).strength == 0


def test_abstain_if_controls_indistinguishable():
    def one(strength, positive):
        return dict(domain="test", group="g", layout=dict(strength=strength), positive=positive)

    rows = [one(0.85, True)] * 24 + [one(0.5, False)]
    res = choose(rows)
    assert res["admitted"] and res["selected"]["level"] == 0.55
    res = choose(rows + [one(0.85, False)])
    assert not res["admitted"] and res["selected"]["level"] is None
