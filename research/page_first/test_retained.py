"""Compare the fused query and page program with its original unpadded equations."""

import torch
import pytest
from torch.nn import functional as F
from equisymbol import retained_language as lib
from equisymbol.page_first import Field, Memory, split
from .verify import single, local
from .test_page import example, model


def cell(f):
    pad = 320 - f.marks.size(1)
    return Field(
        F.pad(f.words, (0, 160 - f.words.size(1)), value=1),
        F.pad(f.marks, (0, pad)),
        F.pad(f.optics, (0, 0, 0, pad)),
        F.pad(f.layout, (0, 0, 0, pad)),
        f.sizes,
    )


@torch.inference_mode()
def test_recorded_equations():
    f = example()
    net = model()
    view = single(f, 0)
    words, marks, pixels, info = local(view, False)
    n = marks.size(1)
    page = lib.side(net, cell(Field(words, marks, pixels, info, torch.tensor([[0, n]]))))
    assert n == 3
    for index in (0, 1):
        request = single(f, index)
        fields = cell(request)
        offset = split(fields.words)
        cut = int(offset)
        q = int(request.sizes[0, 0])
        state = Memory(torch.randn_like(page.h), torch.randn_like(page.visual))
        state.h[:, cut : cut + words.size(1)] = page.h[:, : words.size(1)]
        state.h[:, cut + words.size(1) :] = 0
        state.visual[:, q : q + n] = page.visual[:, :n]
        state.visual[:, q + n :] = 0
        out = lib.finish(net, fields, state, offset.flatten())
        expected = net(request)
        width = expected.size(1)
        torch.testing.assert_close(out[:, :width], expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(lib.response(out), lib.response(expected), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "args", [((96, 0.8), 2, 5, 6), ((192, 0.1), 1, 2, 6), ((192, 0), 1, 6, 6), ((191, 0.1), 1, 5, 6)]
)
def test_bad_address(args):
    with pytest.raises(ArithmeticError):
        lib.endpoints(*args)


def test_limit_includes_end():
    assert lib.endpoints((2 * 96 + 95, 0.65), 2, 98, 6) == (0, 96, 0.65, 6)
