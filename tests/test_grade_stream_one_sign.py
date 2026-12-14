from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from PIL import Image
import pytest

from research.grade_stream_one_sign import decisions, rates, averages, preserved
from radial.stream_one_sign import AutoInput
from radial.stream_folio import Glyph, png


def test_pairs_preserve_blocks_and_square_decisions():
    table = defaultdict(dict)
    for k in range(8):
        for v, (w, h, p) in dict(
            first=(30, 40, 1), second=(40, 30, 1), square=(32, 32, 0), horizontal=(90, 30, 0.5)
        ).items():
            table[v][k] = decisions(dict(width=w, height=h, p=p, direct=p > 0.8))
    assert (
        table["second"][2]["square"]
        and table["first"][3]["square"]
        and not table["horizontal"][3]["half"]
    )
    result = rates(table, np.random.default_rng(34))
    assert result["calibrated_minus"]["square"]["lower_upper"] == [0.5, 0.5]
    assert result["arms"]["always"]["mean"]["balanced_pair"] == 0.5
    assert result["arms"]["camera"]["mean"]["balanced_pair"] == 0.5
    del table["first"][0]
    with pytest.raises(AssertionError):
        rates(table, np.random.default_rng(34))


def test_pair_rates_pool_both_directions():
    v = averages(
        dict(
            first=[True, True],
            second=[True, False],
            square=[True, False],
            horizontal=[True, False],
            vertical=[False, False],
        )
    )
    assert np.allclose(v["balanced_square"], [0.5, 0.75])
    assert np.allclose(v["false_pair"], [0.5, 0])


def test_check_carriers_and_reject_painted_corner():
    helper = SimpleNamespace(threshold=0.86, weight_sha="fixture", probability=lambda img: 0.97)
    reader = AutoInput(helper)
    a = Image.new("RGBA", (21, 33), (19, 23, 30, 0))
    a.putpixel((6, 8), (80, 99, 67, 255))
    raw = png(a)
    output = preserved(reader, raw, Glyph.from_image(a).digest)
    assert output["rgb_under_transparent"] == output["transparent"] == 21 * 33 - 1
    a.putpixel((1, 2), (20, 23, 30, 0))
    with pytest.raises(AssertionError):
        preserved(reader, raw, Glyph.from_image(a).digest)
