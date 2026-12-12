from pathlib import Path

from PIL import Image
import numpy as np
import pytest
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_contextual import Context, Factors
from radial.stream_folio import Folio, Glyph
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_tape import Joint
from radial.stream_raster import Tiles
from radial.glyph_sign import Sign
from research.fit_stream_context import candidates, direct, exchanges
from research.grade_stream_context import pairs
from research.stream_context_material import select


@pytest.fixture(scope="module")
def lens():
    torch.manual_seed(72)
    codec = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    layer = Joint(Alphabet.native(Spellings(Tiles.load()), codec))
    chars = tuple("你着在那里这是上天𪚥龘国可")
    net = StreamLM(LanguageConfig(width=24, heads=3, kv=1, depth=2, hidden=40, context=128))
    return Context(net.eval(), Sign(len(chars)).eval(), chars, layer)


def source(lens):
    before = lens.words.spelling.render("A在".encode())
    after = lens.words.spelling.render("那里。".encode())
    pic = Glyph.from_image(Image.fromarray(np.eye(19, dtype="u1") * 245), text="天", suggested="你")
    return Folio((*before.cells, pic, *after.cells))


def test_metadata_cannot_assign_a_modern_reading(lens):
    x = source(lens)
    r = lens.read(x, (0.25, 0.5))
    assert r.index == 2 and r.visual.project() == "A在\ufffc那里。"
    assert r.proposed == "A在" + r.character + "那里。"
    assert r.visual.strip_labels() == x.strip_labels()
    assert direct(lens, x, r.index, r.factors) < 1e-4
    for s in (lens.joint.encode(x.strip_labels()), x.framed()):
        rr = lens.read(s, (0.25, 0.5))
        assert rr.character == r.character and rr.factors == r.factors


def test_unusual_utf8_and_cache(lens):
    f = source(lens)
    with torch.inference_mode():
        ids, cache, start, opts = lens._prefix("A在")
        words = ("𪚥", "龘", "国", "字")
        head, tail = lens._terms(
            cache, start, [lens.words.encode(s) for s in words], lens.words.encode("那里。")
        )
        assert direct(lens, f, 2, Factors(words, (1.0,) * 4, head, tail, words[0])) < 1e-4


def test_edit_real_field(lens):
    f = source(lens)
    r = lens.read(f, (0.25, 1))
    i = (r.chosen + 1) % len(r.factors.chars)
    from radial.stream_field import walsh

    def change(z):
        output = torch.zeros_like(z)
        output[0, i] = 9.0
        return walsh(output)

    z = lens.read(f, (0.25, 1), edit=change)
    assert z.chosen == i and z.character != r.character and z.visual == r.visual


def test_reject_ambiguous_slots(lens):
    f = source(lens)
    for src in (f.take([1, 3]), f.take([2, 2]), Folio((Glyph.from_image(Image.new("L", (16, 16))),))):
        with pytest.raises(ValueError):
            lens.read(src, (1.0, 1.0))


def test_select_occurrences_before_scoring():
    t = "天" * 24 + "字" + "地" * 4
    assert select(t, "1", {"字": [1]}, set()) == 24
    assert select(t, "1", {"字": [1]}, {"天" * 24 + "地" * 4}) is None
    assert select(t + "a", "2", {"天": [1]}, set()) is None
    assert select(t[:4] + "\n" + t[5:], "1", {"字": [1]}, set()) is None
    lhs = Folio(tuple(Glyph(1, 1, b"abcd") for _ in range(29)))
    rhs = Folio(tuple(Glyph(1, 1, b"efgh") for _ in range(29)))
    d = exchanges(lhs, rhs)
    assert d["other_image"].cells[24] == rhs.cells[24]
    assert d["other_text"].cells[25] == rhs.cells[25]
    assert d["other_text"].cells[24] == lhs.cells[24]


def test_prediction_and_joint_bootstrap():
    f = Factors(("山", "水"), (2.0, 1.0), (-1.0, -1.0), (-12.0, -1.0), "山")
    best = candidates([f], [dict(head="水")], False)[0]
    assert best["weights"] == [0, 2] and best["correct"] == 1
    assert candidates([f], [dict(head="水")], True)[0]["correct"] == 0
    ans = pairs(
        [
            dict(
                letter=s,
                success=dict(
                    full=True,
                    causal=True,
                    visual=False,
                    other_text=False,
                    other_image=False,
                    prefix=False,
                ),
            )
            for s in "中国国"
        ]
    )
    assert ans["visual"]["interval"] == [1.0, 1.0] and ans["causal"]["interval"] == [0.0, 0.0]
