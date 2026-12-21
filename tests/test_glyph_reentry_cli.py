import numpy as np
import pytest
import torch
from PIL import Image
from io import BytesIO
from dataclasses import dataclass
from types import SimpleNamespace

from equisymbol import find_print as api, quote_print
from equisymbol.visual_dialogue import search_ink, reading, print_location
from radial.stream_folio import Glyph, Folio, png
from radial.ilm.tokens import Pieces


class Lens:
    def inspect(self, pic):
        return search_ink.Photograph(
            pic.size,
            np.array([[0, 0, 24, 32], [24, 0, 48, 32]]),
            np.array([0.5, 0.4]),
            np.eye(2),
        )

    def embed(self, images):
        return np.array([[0.0, 1.0]])


def test_search(tmp_path):
    finder = api.Finder(Lens(), {})
    page = Image.new("RGB", (48, 32), "white")
    page.putpixel((29, 8), (144, 43, 56))
    view = finder.index(png(page))
    packet = Folio((Glyph.from_image(page.crop((24, 0, 48, 32))),))
    items = [
        "天",
        Pieces.external(["天".encode()]),
        reading.spelled("天"),
        packet,
        png(page),
    ]
    for i, query in enumerate(items):
        result = finder.search(query, view=view)
        assert result.bounds == [24, 0, 48, 32]
        assert result.packet.ink.cells[0].pixels()[8, 5].tolist() == [144, 43, 56, 255]
        data, files = result.export()
        assert data["selection"]["index"] == 1
        assert Image.open(BytesIO(files["word.png"])).size == (24, 32)
        assert (
            reading.opaque(files["word.eqg"]).fingerprint
            == result.packet.ink.fingerprint
        )
        assert api.photo(result.packet).size == (24, 32)
        if not i:
            result.save(tmp_path / "out")
            with pytest.raises(FileExistsError):
                result.save(tmp_path / "out")
    with pytest.raises(ValueError):
        api.photo(Folio(packet.cells * 2))


def test_choice_hook_uses_generated_strip(monkeypatch):
    @dataclass
    class Note:
        about: dict
        grids: tuple
        turn: object

    class Source:
        count = 0

        def __init__(self, thing):
            pass

        def net(self, t):
            return t

        def ask(self, *parts, page):
            Source.count += 1
            rec = self.net(torch.full((1, 1, 5), 0.0))
            init = print_location.locate(rec.numpy()[0], (1, 1), page.size).box
            turn = SimpleNamespace(page=SimpleNamespace(picture=lambda: page))
            note = Note(dict(components=dict(writer=3)), ((1, 1),), turn)
            return Example(note, None, init, "distribution")

    @dataclass
    class Example:
        reply: object
        crop: object
        bounds: list
        mode: str

        @property
        def answer(self):
            return SimpleNamespace(displayed=SimpleNamespace(ink=reading.spelled("天")))

    monkeypatch.setattr(quote_print, "Reader", Source)
    reader = api.Reader(None, api.Finder(Lens(), {}))
    for i in range(2):
        ans = reader.ask("text", page=Image.new("RGB", (48, 32), "white"))
        assert ans.bounds == [24, 0, 48, 32] and ans.selection.mode == "combined"
        assert ans.detail["initial"] != ans.bounds
    assert Source.count == 2
