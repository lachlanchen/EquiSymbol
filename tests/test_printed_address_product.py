from types import SimpleNamespace
from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from equisymbol import quote_print as q
from research.printed_address import product


def test_supplied_regions():
    rgb = np.arange(24 * 36 * 3, dtype=np.uint8).reshape(24, 36, 3)
    im = Image.fromarray(rgb)
    rect = [10, 3, 21, 9]
    answer = SimpleNamespace(
        export=lambda: ({"files": {}}, {}),
        turn=SimpleNamespace(page=SimpleNamespace(picture=lambda: im)),
    )
    glyph = q.Glyph.from_image(im.crop(rect))
    packet = q.Carrier.make(q.lexicon(), q.Folio((glyph,)))
    s = q.Selection(answer, packet, rect, "distribution", "asset")
    info, files = s.export()
    assert info["selection"]["box"] == rect and files["word.eqg"] == packet.payload
    np.testing.assert_array_equal(
        np.asarray(Image.open(BytesIO(files["word.png"])))[:, :, :3], rgb[3:9, 10:21]
    )
    with pytest.raises(ValueError):
        q.Selection(answer, packet, [10, 3, 22, 9], "distribution", "asset").export()


def test_examples():
    plan, pages = product.acquire(
        "16064b5fe26632f38fdeea0249f251c2c018175ba1568f956cbffc4fe7855f25"
    )
    assert len(pages) == 3 and len(plan["examples"]) == 24
    assert len({x["target"] for x in plan["examples"] if x["image"] == "station"}) == 11
