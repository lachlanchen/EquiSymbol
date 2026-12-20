"""Transport and inference, with no real weight or evaluated content."""

from dataclasses import replace
from pathlib import Path

from PIL import Image
import pytest
import torch

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading as r
from radial.ilm.tokens import lexicon, vocabulary, Pieces


class Scanner:
    def encode(self, text, **kw):
        return list(text.encode())

    def decode(self, ids, **kw):
        return bytes(ids).decode()


def test_receive_from_pixels_and_change():
    line = "Use 水 then 火.\nTell me what changed."
    a = r.take(line)
    assert (
        r.take(Pieces.native(vocabulary().encode(line))) == a == r.restore(a.assets())
    )
    assert r.take(Carrier.make(lexicon(), a.glyphs)) == a
    assert a.inspect()["unknown"] == 0 and a.question(Scanner()) == (line, True)
    assert a.question(Scanner(), sight=True)[1] is False
    blank = r.take("word").glyphs.cells[0]
    changed = a.replace(4, replace(blank, text="水"))
    assert changed.lexical(Scanner()) == line[:4] + "w" + line[5:]
    changed = changed.replace(
        4, r.Glyph.from_image(Image.new("RGB", (24, 32), "green"), text="水")
    )
    assert changed.inspect()["unknown"] == 1 and changed.spelling() is None
    assert changed.question(Scanner()) == (changed.glyphs, False)
    assert r.restore(changed.assets()) == changed
    assert a.spelling() == line


def test_changed_spelling_and_roles():
    class Bad(Scanner):
        def decode(self, ids, **kw):
            return "different"

    assert r.take("Title").lexical(Bad()) is None
    assert r.take("<|im_start|>visitor").lexical(Scanner()) is None
    odd = r.take("字" + chr(0x10FFFE))
    assert odd.inspect()["escapes"] >= 1 and r.restore(odd.assets()) == odd
    with pytest.raises(ValueError):
        r.take(" \n")
    with pytest.raises(ValueError):
        r.restore({"words.eqg": odd.assets()["glyphs.eqg"]})


@pytest.mark.parametrize(
    "boxes",
    [
        [],
        [
            r.layout.Place((5, 8, 39, 44), 0, 0.8),
            r.layout.Place((34, 20, 69, 55), 0, 0.7),
        ],
    ],
)
def test_camera(monkeypatch, boxes):
    im = Image.new("RGB", (147, 70), "grey")
    im.paste((255, 0, 0), (78, 41, 121, 51))
    monkeypatch.setattr(
        r.layout, "read", lambda det, pic: r.layout.Page.take(pic, boxes)
    )
    page = r.take(r.png(im), object())
    assert page.lexical(Scanner()) is None and len(page.glyphs) == len(boxes)
    assert r.restore(page.assets()).picture().tobytes() == im.tobytes()
    assert page.picture().getpixel((80, 43)) == (255, 0, 0)
    if boxes:
        edited = page.replace(0, r.take("Z").glyphs.cells[0])
        assert edited.picture().tobytes() != im.tobytes()
        assert r.restore(edited.assets()) == edited
    with pytest.raises(ValueError):
        r.restore(dict(page.assets(), **{"words.eqg": b"lost"}))


def test_single_inference(tmp_path):
    from research.printed_questions.prepare import processor
    from test_visual_trace import tiny

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Local tokenizer")
    torch.set_num_threads(1)
    model = r.session.Model(
        processor(), tiny(), torch.nn.Identity().eval(), name="test"
    )
    model.about = {"test": True}
    text = "Read the next line."
    q = r.take(text)
    for force in (False, True):
        a = r.ask(model, text, sight=force, limit=2)
        b = r.ask(model, r.restore(q.assets()), sight=force, limit=2)
        assert a.lexical != force and a.glyphs.payload == b.glyphs.payload
        result, assets = a.export(model)
        root = tmp_path / str(force)
        r.exchange.save(root, result, assets)
        assert r.folder(root / "question") == q
        assert a.glyphs.ink == r.opaque((root / "answer.eqg").read_bytes())
