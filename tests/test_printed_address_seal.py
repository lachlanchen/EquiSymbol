from zipfile import ZipFile
from PIL import Image
from io import BytesIO
import pytest
import numpy as np
from research.printed_address import emit, seal, study as s
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import regional_evidence as e, print_location as m
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon


def test_physical_emission():
    x = np.random.default_rng(122).normal(size=(2, 8, 1152)).astype(np.float16)
    heads = {
        k: (m.network() if k in m.RULES else e.Field(True))
        for k in ("distribution", "absolute", "patch", "vizwiz")
    }
    img = Image.fromarray(np.arange(24 * 12 * 3, dtype=np.uint8).reshape(12, 24, 3))
    logits, maps, timing = emit.locate(heads, [0.125, 0.25, 0.5, 0.75], img, x, (2, 4))
    assert logits.keys() == heads.keys() and set(maps) == set(s.MODELS)
    assert min(timing.values()) > 0
    frame = maps["distribution"]
    image = m.crop(img, frame["box"])
    raw = Carrier.make(lexicon(), Folio((Glyph.from_image(image),))).payload
    data = BytesIO()
    name = c.digest(raw)
    answer = dict(glyph_packet=name, maps=maps)
    with ZipFile(data, "w") as z:
        z.writestr(name + ".eqg", raw)
    seen = set()
    with ZipFile(data) as z:
        seal.returned(z, seen, img, answer)
        assert seen == {name}
        with pytest.raises(ValueError):
            seal.returned(z, seen, Image.new("RGB", img.size), answer)


def test_empty_mask():
    info = emit.patch(Image.new("RGB", (100, 50)), np.full((2, 3), -1.0))
    assert info["selected"] == 0 and info["glyph"] is None and info["box"] is None
