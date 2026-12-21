from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from equisymbol.visual_dialogue import reading, search_ink, word_vision
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.glyph_reentry import emit, seal


def test_issued_versus_other():
    fields = np.zeros((1, 5), "<f4").tobytes().hex()

    class Net:
        def inspect(self, page):
            return search_ink.Photograph(
                page.size,
                np.array([[2, 3, 8, 15], [16, 23, 19, 30]]),
                np.array([0.9, 0.8]),
                np.eye(2, word_vision.DIM, dtype=np.float32),
            )

        def embed(self, tiles):
            return np.eye(2, word_vision.DIM, dtype=np.float32)[[1]]

    pic = Image.new("RGB", (24, 32), "white")
    pic.putpixel((17, 24), (100, 40, 20))
    claims = {
        "intact": Carrier.make(lexicon(), reading.spelled("月")).payload,
        "exchanged": Carrier.make(lexicon(), Folio(())).payload,
    }
    rec = dict(rgb="fixture", ordinal=0, id="id", grid=(1, 1), size=list(pic.size))
    frame = (rec, pic, claims, {k: fields for k in claims})
    fd = BytesIO()
    memory = BytesIO()
    with ZipFile(memory, "w") as z:
        item = emit.observe(Net(), *frame, fd, emit.Bank(z))
    assert item["views"]["intact"]["arms"]["reply"]["choice"] == 1
    assert item["views"]["exchanged"]["arms"]["reply"]["choice"] == 0
    with ZipFile(memory) as z:
        fd.seek(0)
        n, u, error = seal.verify(frame, item, z, {}, fd)
        assert n == 2 and u == 1 and error < 1e-10
        item["views"]["intact"]["arms"]["combined"]["score"] += 0.001
        fd.seek(0)
        with pytest.raises(ValueError):
            seal.verify(frame, item, z, {}, fd)


def test_reject_unbound_code():
    buf = BytesIO()
    note = emit.store(buf, np.eye(1, word_vision.DIM))
    with pytest.raises(ValueError):
        seal.from_bytes(buf, note)
    with pytest.raises(ValueError):
        seal.from_bytes(BytesIO(b"-" * note["bytes"]), note)
    with pytest.raises(ValueError):
        seal.check(dict(files={}))
