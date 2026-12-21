from types import SimpleNamespace
import numpy as np
from PIL import Image
from radial.stream_folio import Glyph, Folio
from research.quotation_transfer import score as s, press, emit


def test_multiple_and_truncation():
    assert not s.valid((1, 2), "80,0", "en", "0", {(3, 4)})
    assert s.valid((1, 4), "x 0 y", "en", "0", {(2, 3)})
    assert s.valid((0, 1), "A. C", "science", "A", {(0, 1)})
    src = dict(group="en", q="a", mode="photo", photo="plain")
    d = {(v, k): (0, 1) for v in press.TEST for k in emit.READERS}
    units = s.make_tables(
        [(src, None, d), (dict(src, photo="second"), "5", d)], {"a": "5"}
    )
    assert not any(units["photo", "en"]["a"]["plain"].values())
    assert all(units["photo", "en"]["a"]["second"].values())


def test_transfer_requires_safety_and_latent_beats_augmentation():
    def flat(i):
        return np.arange(112) < i

    a = {
        g: {
            (v, k): flat({"original": 12, "predict": 60, "prints": 33}[k])
            for v in s.VIEWS
            for k in emit.READERS
        }
        for g in emit.GROUPS
    }
    d = s.differences(a)
    assert s.choose(d) == dict(
        transfer=dict(prints=True, predict=True), latent=True, selected="predict"
    )
    d["original"]["predict-original"]["en"]["ci"][0] = -0.03
    assert s.choose(d)["selected"] == "prints"
    d["all_new"]["prints-original"]["balanced"]["ci"][0] = 0.0
    assert s.choose(d)["selected"] == "original"
    d["original"]["predict-original"]["en"]["ci"][0] = -0.02
    d["all_new"]["predict-prints"]["balanced"]["ci"][0] = 0.0
    assert s.choose(d)["selected"] == "original"


def test_unknown_identity_and_no_cell():
    x = Glyph.from_image(Image.new("L", (9, 10), 140))
    packet = SimpleNamespace(
        ink=Folio((x, x)), characters=(None, "x"), unidentified=((0, 1),)
    )
    p = press.Press(press.TEST)
    for k in press.TEST:
        r = emit.draw(p, k, packet)
        assert r.cells[0] == x
        assert sum(p.counts[k].values()) == 2
    assert emit.read(None, Folio(()))[0] == dict(start=None, stop=None, mass=None)
