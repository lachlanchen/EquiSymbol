"""A real reader is tested later. These checks concern the visual carrier."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image
import torch

from radial.stream_folio import Glyph, Folio
from radial.stream_typebank import Table, Matcher, Encoder, pair, rectangle, compile_bank
from research.stream_print_bank import paint, fit_index, NOVEL


def noisy(i):
    a = np.random.default_rng(i).integers(0, 256, (43 + i, 46, 4), dtype=np.uint8)
    return Glyph.from_image(Image.fromarray(a))


def test_no_name():
    torch.manual_seed(14)
    net = Encoder().eval()
    reader = Matcher(net)
    a, b, c = map(noisy, (1, 2, 3))
    demo = (Folio((a, a)), Folio((b,)), Folio((c, c)))
    original = Folio((replace(c, text="甲"), replace(b, suggested="甲"), replace(a, text="乙"), c))
    result = reader.reference(demo, original)
    assert result.selected.project() == "\ufffc" * 4
    assert result.query == original
    assert result.selected == Folio((c, b, a, c))
    assert result.decision.addresses == (2, 1, 0, 2)
    assert min(result.decision.leads) > 0
    other = reader.reference(demo[::-1], original.strip_labels())
    assert other.decision.addresses == (0, 1, 2, 0)
    assert other.selected == result.selected
    assert result.decision.bank != other.decision.bank
    replacement = reader.reference(demo, original, values=Folio((b, c, a)))
    assert replacement.selected == Folio((a, c, b, a))
    assert replacement.decision == result.decision
    empty = reader.reference(demo, Folio(()))
    assert empty.decision.packet == b""
    assert empty.selected == Folio(())


def test_correction_binding_and_ties():
    keys = torch.eye(128)[:4]
    keys[3] = keys[1]
    table = Table(keys)
    reply = table.predict(keys)
    assert reply.addresses == (0, 1, 2, 1)
    assert reply.leads[-1] == reply.leads[1] == 0
    assert (
        table.recover(replace(reply, packet=bytes([reply.packet[0] ^ 1]) + reply.packet[1:]))
        == reply.addresses
    )
    with pytest.raises(ValueError):
        Table(keys.roll(1, 0)).recover(reply)
    with pytest.raises(ValueError):
        Table(keys * 0.0)
    with pytest.raises(ValueError):
        table.predict(keys * np.nan)


def test_merged_norms():
    x = np.zeros((3, 48, 48), np.uint8)
    x[0, 0, 0] = 13
    x[1, 0, 0] = 100
    x[2, 1, 0] = 140
    points = compile_bank(None, x, [0, 1, 0], 2, chunk=1)
    assert torch.allclose(points[:, 0], torch.tensor([0.5**0.5, 1.0]))
    with pytest.raises(ValueError):
        compile_bank(None, x, [1, 1, 1], 2)


def test_polarity_and_rules():
    img = np.full((24, 20), 255, np.uint8)
    img[5:12, 4:9] = 0
    img[:, 0] = 0
    a = pair(Glyph.from_image(Image.fromarray(img)))
    b = pair(Glyph.from_image(Image.fromarray(255 - img)))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(*a)
    assert np.array_equal(a[1], paint(255 - img[5:12, 4:9]))
    assert not rectangle(np.zeros((21, 1)), True).any()


def test_no_conflicted_masks():
    x = np.arange(5, dtype=np.uint8).reshape(5, 1, 1)
    y = np.arange(NOVEL - 1, NOVEL + 4, dtype="i4")
    seen = {
        sha256(c).hexdigest(): ("ambiguous" if i == 3 else "support", int(y[i])) for i, c in enumerate(x)
    }
    ids, cls, names = fit_index(x, y, None, seen)
    assert ids.tolist() == [1, 2, 4]
    assert cls.tolist() == [0, 1, 2]
    assert names.tolist() == [NOVEL, NOVEL + 1, NOVEL + 3]


def test_training_pipeline():
    from research.train_stream_typebank import draw_order, distort, objective, lattice

    b = 12

    def replay(g):
        mask = torch.arange(24) < 5
        order = draw_order(24, mask, g, b, 2)
        assert mask[order[:, -3:]].all()
        sample = torch.randint(0, 256, (24, 48, 48), dtype=torch.uint8, generator=g)
        return distort(sample[order[1]], lattice("cpu"), g)

    im = replay(torch.Generator().manual_seed(5))
    assert torch.equal(im, replay(torch.Generator().manual_seed(5)))
    assert im.shape == (b, 1, 48, 48) and im.max() <= 1 and im.min() >= 0
    net = Encoder().train()
    vectors = torch.randn(b, 128, requires_grad=True)
    values = net(im)
    loss, rate = objective(values, vectors, torch.arange(b))
    loss.backward()
    assert loss > 0 and 0 <= rate <= 1 and vectors.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_addresses_and_intervention():
    from research.check_stream_typebank import compare
    from research.emit_stream_typebank import exposed, replay
    from radial.stream_folio import Folio

    keys = torch.eye(4)
    bank = Table(keys)
    names = "马一三二"
    xy = keys[[2, 0]]
    original = Folio((noisy(5), noisy(3)))
    record = exposed(bank, names, original, "joint", xy)
    assert record["words"] == "三马"
    assert replay(bank, names, record) == (2, 0)
    with pytest.raises(ValueError):
        replay(bank, names, dict(record, words="三三"))
    fake = {
        "learned": {"values": [2, 0, 0], "margin": [1.0, 1.0, 1.0]},
        "raw": {"values": [2, 1, 1], "margin": [1.0, 1.0, 1.0]},
        "moved": {"values": [3, 1, 1], "margin": [1.0, 1.0, 1.0]},
    }
    result = compare(fake, np.array([2, 0, 0]), np.array([0, 1, 0]), 4)
    assert result["move"]["followed"] == 3
    assert result["gain"] == 0.5 and result["identities"] == 2 and not result["pass_transfer"]


def test_matched_books():
    from research.grade_stream_typebank import common, report

    r = common("abc", "0012", "a03")
    assert r["neither"] == 2 and r["rescued"] == 1 and r["ctc_extra"] == 1
    labels = ["字形", "刻字", "一人", "水"]
    mock = [
        dict(ordinal=i, group=str(i // 2), image=str(i), ctc=y[1:], old="", index=y)
        for i, y in enumerate(labels)
    ]
    scores, rows = report(mock, labels)
    assert len(rows) == len(labels) and scores["strict_gain"]
    assert scores["positions"]["both"] == 3
    assert scores["tests"]["ctc"]["ci"][0] == 0.5
