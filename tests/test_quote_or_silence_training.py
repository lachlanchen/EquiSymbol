import numpy as np
import torch
import pytest
from equisymbol import quote_or_silence as model
from equisymbol.evidence_reader import EvidenceReader
from research.quote_or_silence import train as m


def test_update_and_identical_restart():
    device = torch.device("cpu")
    reader = EvidenceReader(50, depth=12).eval().requires_grad_(False)
    reader.book.codes.random_(0, 256)
    head, opt, metadata = m.create(reader, device)
    rng = torch.Generator().manual_seed(5)
    batch = model.Field(
        torch.tensor([[0, 6, 2, 8, 9, 2]] * 3),
        torch.tensor([[1, 1, 3, 4, 4]] * 3),
        torch.randn(3, 5, 384, generator=rng),
        torch.randn(3, 5, 18, generator=rng),
        torch.tensor([[2, 3]] * 3),
    )
    view = model.locate(reader, batch)
    idx = view.site - 192
    bad = idx[1].item() != 0
    gold = torch.tensor([idx[0].item(), 0 if bad else 1, -1])
    assert m.labels(view, batch, gold).tolist() == [0, 1, 2]
    z = m.step(reader, head, opt, batch, gold, 1, check=True)
    assert z[3:].tolist() == [1, 1, 1]
    assert metadata["initial"] != m.signature(head)
    del opt, head
    again, _, meta = m.create(reader, device)
    assert meta == metadata and m.signature(again) == metadata["initial"]


def test_rate():
    assert m.rate(256) == 1 and abs(m.rate(m.STEPS) - 0.1) < 1e-12
    with pytest.raises(ValueError):
        m.rate(0)
    x = np.array([[0.0, 3.0, 2.0, 7.0, 12.0, 13.0]])
    assert m.verify_rows(x)["truth"] == [7, 12, 13]
    with pytest.raises(AssertionError):
        m.verify_rows(x + 1)
