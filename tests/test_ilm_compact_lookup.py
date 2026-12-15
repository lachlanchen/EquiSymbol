"""No reader labels. A synthetic alphabet includes blanks, synonyms and duplicate images."""

import torch
import pytest
from PIL import Image, ImageDraw
from radial.ilm.language import Glyph, Folio, Input
from radial.ilm.impressions import mask
from radial.ilm.miniature import Miniature
from equisymbol.relations import VisualIndex, Gate
from equisymbol.alphabet import Alphabet
from radial.ilm.mark_encoder import Encoder


def page(*numbers):
    pictures = []
    for i in numbers:
        canvas = Image.new("L", (29, 29), 255)
        if i:
            ImageDraw.Draw(canvas).polygon([(1, i), (2 * i, 28), (28, 27 - 2 * i), (27, 2 + i)], fill=0)
        pictures.append(Glyph.from_image(canvas))
    return Input().stream(Folio(tuple(pictures)))


@pytest.mark.parametrize("model", [Encoder, Miniature])
def test_column_positions(model):
    torch.manual_seed(768)
    net = model().eval().requires_grad_(False)
    ref = page(2, 0, 4, 4)
    more = page(0, 0, 0, 7)
    query = page(0, 4, 7, 2)
    index = VisualIndex(net, ref, more)
    assert index.vector_bytes == 2 * 3 * 4 * (128 if model == Encoder else 64)
    a = index.align(query, chunk=1)
    b = index.align(query, chunk=4)
    assert a.hits == b.hits
    if model == Encoder:
        assert a.hits == Alphabet(net, ref, more).align(query).hits
    assert a.hits[0] is None
    assert a.hits[1].position == 2 and a.hits[1].gap == 0
    assert (a.hits[2].position, a.hits[2].view) == (3, 1)
    assert a.hits[3].position == 0
    assert a.visual(Gate(2.0, 0.1)).cells == query.cells
    with pytest.raises(ValueError):
        index.lookup()
    with pytest.raises(ValueError):
        VisualIndex(net, ref, page(1, 1, 1, 1))


def test_batch_pads_and_protects():
    net = Miniature().eval().requires_grad_(False)
    ref = page(1, 0, 4, 6)
    index = VisualIndex(net, ref)
    read = index.lookup(batch=2)
    data = torch.stack(
        [torch.tensor(list(mask(ref.cells[j])), dtype=torch.uint8).reshape(32, 32) for j in (2, 3, 0)]
    )
    result = read(data)
    assert result.tolist() == [1, 2, 0] and [index.slots[q] for q in result] == [2, 3, 0]
    assert read(data[:0]).shape == (0,)
    read(data.flip(0))
    assert result.tolist() == [1, 2, 0]
    with pytest.raises(ValueError):
        index.lookup(graph=True)
    net.layers[1].running_mean.add_(0.1)
    with pytest.raises(ValueError):
        index.align(ref)


def test_dimension_and_norm_guard():
    class Net(Miniature):
        def forward(self, x):
            return torch.zeros(len(x), 3)

    with pytest.raises(ValueError):
        VisualIndex(Net().eval(), page(1))
    with pytest.raises(ValueError):
        VisualIndex(Miniature(), page(1))
