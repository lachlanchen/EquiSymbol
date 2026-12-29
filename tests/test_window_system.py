import numpy as np
import pytest
import torch
from PIL import Image

from equisymbol import phrase_reader as p
from equisymbol import window_reader as m
from equisymbol import window_system as w


def test_capture_free_motion_in_one_reused_endpoint():
    from equisymbol.phrase_runs import Runs

    class Lex:
        bytes = 0
        scores = list(range(10))

        def group(self, keys, sizes):
            n = len(keys)
            assert sizes == [[2, n - 2]]
            return Runs(
                np.ones((1, n + 1), dtype="<u2") * 6,
                np.arange(n, dtype="<u2"),
                np.array([n + 1]),
            )

    net = m.Reader(p.Reader(10)).eval().requires_grad_(False)
    run = w.Run(net, Lex(), False)
    fields = (
        np.ones(7, dtype="<u2"),
        torch.randn(7, 384),
        np.zeros((7, 18), np.float32),
        2,
    )
    for i in (1, 2, 4, 0):
        rec = run.read(m.Window(0, 5, i, i + 1), *fields)
        assert int(rec[0]) // 96 == 2 + i


@pytest.mark.parametrize("mode", ["screen", "always"])
def test_no_quote_on_rejection_and_pixel_evidence_unchanged(mode):
    from equisymbol.reading_session import _Fixed
    from radial.stream_folio import Folio, Glyph

    original = Folio((Glyph.from_image(Image.new("L", (23, 18), 15)),))
    visual = Folio((Glyph.from_image(Image.new("L", (32, 32), 150)),))
    field = _Fixed(original, visual)
    page = w.Page(field, visual, m.windows(1, 1), None, None, None, None, None, False)
    result = w.Result(
        page.quote(0, 1, 0.1), -0.3, 1.0 if mode == "screen" else -1.0, 0, 0, (), 0.8
    )
    if mode == "screen":
        assert result.answer is None
    else:
        assert result.answer.evidence == original and result.answer.visual == visual
