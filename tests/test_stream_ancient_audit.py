from types import SimpleNamespace
from io import BytesIO
import pytest
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import dumps
from radial.stream_tape import Joint
from radial.stream_single_ctc import winner
from research.check_stream_columns import manual
from research.grade_stream_columns import compare, equivalent, confirm
from research.emit_stream_columns import carrier, digest


def test_control_key_orders_and_weighting():
    gold = ["甲", "乙", "天" * 29, "水"]
    cases = [
        dict(
            ordinal=i,
            image=str(i),
            group=i // 2,
            columns=dict(text=y),
            old=dict(text="甲" if i == 0 else "错"),
        )
        for i, y in enumerate(gold)
    ]
    grades, assess = compare(cases, gold)
    assert len(grades) == 4 and assess["tests"]["old"]["mean"] == pytest.approx(0.75)
    assert assess["conditions"]["old"]["scores"]["standard"]["cer"] == 31 / 32
    assert assess["conditions"]["columns_other"]["scores"]["standard"]["edits"] == 60
    assert assess["first"]["first_gain"]["ordinal"] == 1
    cases[0]["ordinal"] = 2
    with pytest.raises(AssertionError):
        compare(cases, gold)


@pytest.mark.parametrize("m", [1, 3])
def test_independent_interval_expansion(m):
    g = torch.Generator().manual_seed(172)
    a = [torch.randn(5 * m, 7, *s, generator=g) for s in [(), (17,), (13,)]]
    w = torch.randn(17, 24, 13, generator=g)
    ref = manual(a, w, m)
    got = winner(a, w, m)
    assert got.indices.tolist() == [r[0] for r in ref]
    assert got.probability.tolist() == pytest.approx([r[1] for r in ref], abs=1e-13)
    for (_, _, second), bound in zip(ref, got.runner_up):
        assert second <= float(bound) + 1e-13


def test_read_wire_without_production_decoder_and_compare_original():
    alphabet = SimpleNamespace(words=(b"x", b"t"), roles=0, spelling=None)
    joint = Joint(alphabet)
    image = Image.new("RGBA", (20, 20), (31, 222, 29, 127))
    image.putpixel((9, 6), (0, 1, 2, 3))
    f = BytesIO()
    image.save(f, format="PNG")
    cells = [
        Glyph.from_image(image.crop(box), box=box)
        for box in [(3, 2, 14, 8), (1, 1, 4, 3), (3, 2, 14, 8)]
    ]
    surface = Folio(tuple(cells))
    message = dumps(joint.encode(surface))
    assert equivalent(message, joint) == [c.rgba for c in cells]
    row = dict(
        attributes=[dict(box=g.box, guess=None, rgba=digest(g.rgba)) for g in cells],
        transport={"a": carrier(joint, surface)},
        columns=dict(text="\ufffc" * 3),
        images=surface.fingerprint,
        deferred=False,
    )
    assert confirm({"a": joint}, f.getvalue(), row) == 3
    row["attributes"][0]["box"] = (0, 1, 11, 7)
    with pytest.raises(AssertionError):
        confirm({"a": joint}, f.getvalue(), row)
