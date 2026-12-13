"""The camera record belongs to the ordered RGBA stream and one live reader."""

from dataclasses import replace
import pytest
import torch
from PIL import Image
from radial.stream_page_memory import Authenticator, unique, Folio, CHANNELS, ROW, TAG, HEADER
from radial.stream_folio import Glyph


def fixture():
    mark = Glyph.from_image(Image.new("RGBA", (6, 3), (15, 55, 12, 0)))
    other = Glyph.from_image(Image.new("RGBA", (6, 3), (15, 55, 12, 1)))
    page = Folio((mark, other, replace(mark, text="山", line=1)))
    r = Authenticator()
    basis = torch.linspace(-2, 2, steps=2 * CHANNELS).view(2, CHANNELS)
    return r, page, basis, r.seal(page.fingerprint, [True, False], basis)


def test_identical_locations_and_no_transcript():
    r, p, b, wire = fixture()
    values = unique(p)
    assert values.cells == p.cells[:2] and unique(p.strip_labels()) == values
    flags, x = r.reopen(p.strip_labels().fingerprint, 2, wire, "cpu")
    assert torch.equal(x, b) and flags == (True, False)
    assert len(wire) == TAG + HEADER.size + 2 * ROW
    x.zero_()
    assert torch.equal(r.reopen(p.fingerprint, 2, wire, "cpu")[1], b)


def test_modified_page_and_repeated_order_rejected():
    r, p, b, w = fixture()
    for modified in [p.take([0, 0, 1]), p.take([0, 1]), p.take([1, 1, 0])]:
        with pytest.raises(ValueError):
            r.reopen(modified.fingerprint, 2, w, "cpu")
    with pytest.raises(ValueError):
        Authenticator().reopen(p.fingerprint, 2, w, "cpu")


def test_all_coordinates_authenticated():
    r, p, b, w = fixture()
    for i in range(len(w)):
        bad = w[:i] + bytes([w[i] ^ 4]) + w[i + 1 :]
        with pytest.raises(ValueError):
            r.reopen(p.fingerprint, 2, bad, "cpu")
    for bad in (w[1:], w[:-1], w + w, b""):
        with pytest.raises(ValueError):
            r.reopen(p.fingerprint, 2, bad, "cpu")


def test_invalid_state_rejected():
    r, p, b, w = fixture()
    for x in [b[:, :-1], b.double(), b * torch.nan]:
        with pytest.raises(ValueError):
            r.seal(p.fingerprint, (0, 1), x)
