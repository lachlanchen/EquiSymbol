from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile
import pytest
import torch
from torch import nn
from equisymbol import interval_reader as r
from research.interval_fibres import seal


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.book = nn.Embedding(10, 2)

    def forward(self, words):
        # Untrained ties in runs with unequal extent.
        return SimpleNamespace(raw=self.book(words) * 0)


class Both(nn.Module):
    def forward(self, f, g, obs):
        a = obs.raw.new_zeros(len(f.words), g.size)
        b = obs.raw.new_zeros(g.rows.shape)
        return r.cuts.lift(a, b, g)


def test_conserve_prior():
    data = r.cuts.Field(
        torch.tensor([[0, 7, 2, 2, 5, 8, 2]]),
        torch.tensor([[1, 4 + 1024, 4 + 2048, 5 + 3072]]),
        torch.ones(1, 4, 384),
        torch.zeros(1, 4, 18),
        torch.tensor([[1, 3]]),
    )
    results = {}
    for name, (w, law) in r.LAWS.items():
        model = r.Readout(Prior(), Both() if w else None, law)
        results[name] = model(data).argmax().item()
        assert len(model.book.codes) == 10 and model.inventory()["floating"] == 20
    assert results == dict(conserve=288, flat=96, remove=96, add=288, prior=97)


def test_reject():
    with pytest.raises(ValueError):
        r.Readout(Prior(), Both(), 2)
    with pytest.raises(ValueError):
        r.Readout(Prior(), None, 1)
    with pytest.raises(ValueError):
        r.Readout(Prior(), Both(), None)


def test_piece():
    b = BytesIO()
    k = seal.c.digest(b"marks")
    with ZipFile(b, "w") as z:
        z.writestr(k, b"marks")
    with ZipFile(b) as z:
        assert seal.catalog(z, {k})["decompressed_bytes"] == 5
        with pytest.raises(AssertionError):
            seal.catalog(z, set())
    with ZipFile(b, "w") as z:
        z.writestr(k, b"marks.")
    with ZipFile(b) as z:
        with pytest.raises(AssertionError):
            seal.catalog(z, {k})
