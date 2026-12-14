from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file
from radial.stream_stroke_recurrence import Strokes, from_bytes, optical_model, to_bytes
from research import reserve_stream_stroke_recurrence as data
from radial.stream_folio import Glyph, Folio
from PIL import Image


def g(n):
    return Glyph.from_image(Image.new("RGB", (4, 4), (n, 10, 20)))


def test_reservation():
    a = [(g(1), "1"), (g(2), "2"), (g(3), "1"), None, (g(4), "3")]
    items, counts = data.survey(a, {"2"})
    assert len(items) == 1 and items[0][1] == 4
    assert counts == dict(prior=1, missing=1, ambiguous=2)
    assert data.survey(a[::-1], {"2"})[0][0][0] == items[0][0]


def test_stream(tmp_path):
    f = Folio((g(4), g(8)))
    p = tmp_path / "a.zip"
    r = data.pack(f, p)
    assert data.unpack(p, r) == f
    with pytest.raises(ValueError):
        data.unpack(p, {**r, "sha": "broken"})


def test_encoder():
    torch.manual_seed(304)
    net = Strokes()
    assert sum(p.numel() for p in net.parameters()) == 8004
    assert sum(p.numel() for p in net.buffers()) == 867
    called = []
    net.local.register_forward_hook(lambda mod, args, y: called.append((id(mod), tuple(y.shape))))
    z = net(torch.rand(8, 1, 48, 48))
    assert z.shape == (8, 128)
    assert [s[2] for _, s in called] == [12, 12, 6, 6] and len(set(i for i, _ in called)) == 1
    assert torch.allclose(z.norm(dim=1), torch.ones(8))
    z[:, 2].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert net.local.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        net(torch.zeros(3, 1, 48, 43))


def test_roundtrip(tmp_path):
    net = Strokes()
    net(torch.rand(3, 1, 48, 48))
    with pytest.raises(ValueError):
        to_bytes(net)
    net.eval()
    orig = tmp_path / "a.safetensors"
    save_file(net.state_dict(), orig)
    check = optical_model(orig, sha256(orig.read_bytes()).hexdigest())
    raw = to_bytes(check.net)
    assert len(raw) == 35448
    pin = sha256(raw).hexdigest()
    restored = from_bytes(raw, pin)
    assert to_bytes(restored.net) == raw
    assert torch.equal(restored.net.cross.weight, net.cross.weight)
    x = torch.rand(9, 1, 48, 48)
    assert torch.equal(restored.net(x), net(x))
    with pytest.raises(ValueError):
        from_bytes(raw[:-1] + bytes([raw[-1] ^ 1]), pin)
    with pytest.raises(ValueError):
        from_bytes(raw[:-1], sha256(raw[:-1]).hexdigest())
    with pytest.raises(ValueError):
        optical_model(orig, "0" * 64)


def test_query_independent_frame_freeze(tmp_path):
    from research.emit_stream_stroke_recurrence import examine
    from research.grade_stream_stroke_recurrence import verify_plane

    bank = Folio(tuple(g(i) for i in range(5)))
    data = torch.eye(5)
    queries = data.roll(2, dims=0)
    rows = [dict(arms={}) for _ in range(5)]
    rec = examine(data, queries, bank, "small", "x", rows, tmp_path)
    assert not any(verify_plane(rows, rec, tmp_path, "x", "small", bank).values())
    for i, row in enumerate(rows):
        assert row["arms"]["small"]["natural"]["address"] == (i - 2) % 5
    rows[0]["arms"]["small"]["moved"]["address"] = 0
    with pytest.raises(ValueError):
        verify_plane(rows, rec, tmp_path, "x", "small", bank)


def test_tie_on_moving_picture(tmp_path):
    from research.emit_stream_stroke_recurrence import examine
    from research.grade_stream_stroke_recurrence import verify_plane

    data = torch.eye(2)
    queries = torch.ones(1, 2)
    rows = [dict(arms={})]
    rec = examine(data, queries, None, "small", "x", rows, tmp_path)
    assert verify_plane(rows, rec, tmp_path, "x", "small")["ties"] == 1


def test_cluster_grading():
    import numpy as np
    from research.grade_stream_stroke_recurrence import summarize

    def row(i, x):
        return dict(
            index=i,
            arms={
                a: dict(natural=dict(address=y, margin=1.0))
                for a, y in zip(("small", "large", "raw"), x)
            },
        )

    rows = [row(0, [0, 1, 1]), row(1, [0, 1, 1]), row(2, [0, 1, 0])]
    met = summarize(rows, np.array([0, 0, 1]))
    assert met["arms"]["small"]["correct"] == 2
    assert met["arms"]["small"]["mean_by_identity"] == 0.5
    assert met["paired"]["large"]["mean"] == 0
    assert met["paired"]["large"]["gains"] == 2 and met["paired"]["large"]["losses"] == 1
    assert met["paired"]["large"]["interval"] == [-1, 1] and not met["passed"]
    assert met["first"] == dict(gain=0, loss=2, both=None, neither=None)


def test_rotation_rolls_the_competitor():
    from radial.stream_typebank import Table

    kernel = Table(torch.eye(259))
    points = torch.eye(259)[(0, 128, 258), :]
    assert kernel.predict(points).addresses == (0, 128, 258)
    rotated = Table(kernel._keys.roll(1, dims=0))
    assert rotated.predict(points).addresses == (1, 129, 0)


def test_summary_per_view():
    from research.time_stream_stroke_recurrence import summary

    r = summary([12, 99000, 44000, 64000, 128000, 256000])
    assert r["us_per_query"] == 99 / 256 and r["warm"] == 12
