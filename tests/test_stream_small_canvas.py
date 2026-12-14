from dataclasses import replace
from hashlib import sha256

import pytest
import numpy as np
import torch
from radial import stream_small_canvas as m
from radial.stream_folio import Folio, Glyph
from research.stream_glance_lesson import make


def picture(index):
    raw = np.random.default_rng(index).integers(0, 256, (12, 12, 4), dtype=np.uint8)
    return Glyph(12, 12, raw.tobytes())


@pytest.mark.parametrize("arm", m.PRETRAIN)
def test_no_mentor_needed(arm):
    initial = make(arm, "paint").eval()
    net = m.Local(arm).eval()
    net.load_state_dict(initial.state_dict(), strict=True)
    ink = torch.rand(1, 24, 256)
    role = torch.tensor([[m.TURN] + [m.GLYPH, m.MASK] * 10 + [m.TURN, m.PAD, m.PAD]])
    sites = torch.tensor([[7, 2, 0]])
    with torch.inference_mode():
        assert torch.equal(net(ink, role, sites), initial(ink, role, sites))


def example():
    torch.manual_seed(370)
    return m.Restorer(
        m.Local("shift").eval(), m.Paint(m.Configuration()).eval(), m.Thumbnail(compiled=False)
    )


def test_absent_source_and_visible_markup():
    net = example()
    page = Folio(tuple(picture(i) for i in range(18)))
    ids = [17, 0, 3, 7]
    mark = net.render(page, ids)
    for k in (0, 71, 800):
        changed = Folio(
            tuple(
                replace(picture(i + k) if i in ids else s, text="P", suggested="陌", method="fiction")
                for i, s in enumerate(page.cells)
            )
        )
        assert net.render(changed, ids) == mark
    output = mark.apply(page)
    assert output.take(ids) == m.page.page_of(mark.marks)
    assert output.take(i for i in range(len(page)) if i not in ids) == page.take(
        i for i in range(len(page)) if i not in ids
    )
    assert net.render(page, [], sites=ids).marks != mark.marks


@pytest.mark.parametrize("n", [1, 2, 23, 766, 767, 1538, 4096])
def test_boundaries(n):
    engine = example()
    p = Folio((picture(1),) * n)

    def trap(_):
        raise AssertionError("Exposed hidden source")

    engine.sensor = trap
    assert len(m.page.read_sheet(engine.render(p, range(n), sites=range(n - 1, -1, -1)).marks)) == n


def test_reject_bad_holes():
    engine = example()
    p = Folio((picture(2),) * 10)
    for bad in [[], [0, 0], [1.5], [11], [True], [-1]]:
        with pytest.raises(ValueError):
            engine.render(p, bad)


@pytest.mark.skipif(
    not m.FOLDER.exists(), reason="Run research.project_stream_canvas on the release host"
)
def test_recorded_parts_are_separable():
    names = m.interpreter()
    assert names.weights == m.PARTS["names"]
    painter = m.components()
    assert sum(p.numel() for p in painter.parameters()) == 262912
    ink = example().render(Folio((picture(2),) * 4), [3]).marks
    assert names.read(ink).image == sha256(ink).hexdigest()
