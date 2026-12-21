"""Synthetic signals exercise all stops and the blind evidence check."""

from io import BytesIO
from zipfile import ZipFile
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from radial.stream_folio import png
from research.visual_subject_role import emit as e, seal


class Alphabet:
    def __init__(self, name):
        self.name = name

    def read(self, image, x, y):
        return seal.n.Reading(
            self.name, 0.95 if self.name else 0.12, 0.4, False, round(x), round(y), 3
        )


def locator(visible, name):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.ones(1))

        def forward(self, x, wh):
            b, k, h, w = x.shape
            y, c = torch.meshgrid(
                torch.arange(h // 4), torch.arange(w // 4), indexing="ij"
            )
            xy = torch.stack((c, y), dim=-1).reshape(b, -1, 2) * 8
            mask = (xy < wh[:, None, :]).all(-1)
            z = torch.full((1, mask.shape[1] + 1), -50.0)
            z[:, :-1].masked_fill_(~mask, -torch.inf)
            z[0, 5 * (w // 4) + 9] = 20 if visible else -50
            z[0, -1] = 0
            return z, xy.float() + 4

    return e.subject.Locator(Net().eval(), Alphabet(name))


@pytest.mark.parametrize(
    "visible,name,stop",
    [(True, "火", "identified"), (True, None, "unread"), (False, None, "absent")],
)
def test_complete(visible, name, stop, monkeypatch):
    monkeypatch.setattr(e, "lexicon", lambda: None)
    store = {}

    def stub(table, stream):
        raw = stream.cells[0].rgba
        store[raw] = stream
        return SimpleNamespace(payload=raw)

    monkeypatch.setattr(e, "Carrier", SimpleNamespace(make=stub))
    monkeypatch.setattr(seal.reading, "opaque", store.__getitem__)
    image = Image.new("RGB", (166, 95), "white")
    image.putpixel((76, 44), (0, 0, 0))
    with ZipFile(BytesIO(), "w") as z:
        fd = BytesIO()
        r = e.read(locator(visible, name), png(image), e.Cuts(z).add, fd)
        fd.seek(0)
        assert seal.verify(image, r, fd, z, set()) == stop
        assert r["name"] == name
        assert fd.tell() == len(fd.getvalue())
        raw = fd.getvalue()
        with pytest.raises(ValueError, match="Changed site"):
            seal.verify(image, r, BytesIO(raw[:-1] + bytes([raw[-1] ^ 1])), z, set())
        if visible:
            image.putpixel((76, 44), (125, 0, 0))
            fd.seek(0)
            with pytest.raises(AssertionError):
                seal.verify(image, r, fd, z, set())


def test_balanced_clocks():
    order = [e.order(k) for k in range(10)]
    assert all(set(col) == set(e.s.READERS) for col in zip(*order[:5]))
    assert all(a == b[::-1] for a, b in zip(order[:5], order[5:], strict=True))
