import hashlib
from dataclasses import replace
import sys
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from radial import stream_example_bank as b
from radial.stream_sign_readings import native
from radial.stream_folio import Folio, Glyph, png
from radial.stream_exchange import dumps


class Shape(torch.nn.Module):
    def see(self, tile):
        flat = torch.as_tensor(tile).float().reshape(6, 8, 6, 8).mean((1, 3)).reshape(1, -1)
        z = torch.nn.functional.pad(flat, (0, 128 - 36))
        return torch.nn.functional.normalize(z), torch.zeros(1, 9)


def drawing(t):
    a = Image.new("RGBA", (40, 36), (51, 69, 120, 0))
    d = ImageDraw.Draw(a)
    d.line(
        [(7, 4), (30, 30) if t == 0 else (7, 30), (30, 4) if t == 0 else (30, 30)], fill="black", width=3
    )
    return Glyph.from_image(a)


@pytest.fixture(scope="module")
def alphabet():
    return native()


def model(threshold=0.67):
    return b.Learner(Shape().eval(), "f7" * 32, threshold)


def test_pixels_survive_enrollment_and_wire(alphabet):
    reader = model()
    a, z = drawing(0), drawing(1)
    bank = reader.enroll([[replace(a, suggested="水"), png(a.original())], [z]])
    assert bank.samples.cells == (a, z) and len(bank.code) == 96 and bank.counts == (2, 1)
    wire = bank.serialize(alphabet)
    assert b.Bank.deserialize(alphabet, wire) == bank
    assert len(wire) < b.NBYTES
    for i, q in enumerate((a, z)):
        # A different replacement hint and a visible version with margins.
        no_hint = replace(q, text="X", suggested="火")
        wrapped = dumps(alphabet.encode(Folio((no_hint,))))
        larger = Image.new("RGBA", (88, 72), "white")
        larger.paste(q.original(), (11, 9))
        for x in (q, wrapped, no_hint, larger):
            r = reader.apply(bank, x, joint=alphabet)
            assert r.accepted and r.match.slot == i and r.reply == q and r.reply.text is None
            assert r.observation.original == b.one(x, alphabet)
    with pytest.raises(ValueError, match="Damaged"):
        b.Bank.deserialize(alphabet, wire[:-1] + bytes([wire[-1] ^ 1]))
    with pytest.raises(ValueError, match="different"):
        reader.apply(replace(bank, fingerprint="01" * 32), a)
    with pytest.raises(ValueError):
        b.one(Folio((a, z)))


def test_positions_follow_images(alphabet):
    r = model()
    a, z = drawing(0), drawing(1)
    first = r.enroll([[a]])
    assert r.apply(first, a).reason == "single_option"
    larger = r.enroll([[z]], previous=first)
    assert larger.select([0]) == first
    assert r.apply(larger.select([1, 0]), z).match.slot == 0
    assert larger == r.enroll([[a], [z]])
    dup = r.replace(larger, 1, [a])
    same = r.apply(dup, z)
    assert not same.accepted and same.reply == z and same.reason == "ambiguous"
    assert r.replace(dup, 1, [z]) == larger
    with pytest.raises(ValueError):
        larger.select([1, 1])
    with pytest.raises(ValueError):
        r.enroll([[z]] * 33)
    with pytest.raises(ValueError):
        r.enroll([[z] * 6])
    with pytest.raises(ValueError):
        r.replace(larger, -1, [z])


def test_stays_anonymous():
    r = model()
    empty = Image.fromarray(np.zeros((20, 19), np.uint8))
    a, z = drawing(0), drawing(1)
    bank = r.enroll([[a], [z]])
    with pytest.raises(ValueError):
        r.enroll([[a], [empty]])
    assert r.apply(bank, empty).reason == "blank"
    assert model(None).apply(bank, z).reason == "no_cutoff"
    x = model(1.0).apply(bank, z)
    assert not x.accepted and x.reply == z and x.reason == "low_confidence"


def test_cli(tmp_path, monkeypatch):
    model_ = model()
    monkeypatch.setattr(b.Learner, "load", lambda _: model_)
    a, z = drawing(0), drawing(1)
    for i, x in enumerate([a, z]):
        (tmp_path / f"{i}.png").write_bytes(png(x.original()))

    def call(name, args):
        monkeypatch.setattr(
            sys, "argv", ["example-bank", "--release", "demo", "--out", str(tmp_path / name), *args]
        )
        b.cli()

    call(
        "v",
        [
            "--sign",
            str(tmp_path / "1.png"),
            "--sign",
            str(tmp_path / "0.png"),
            "--query",
            str(tmp_path / "0.png"),
        ],
    )
    call("w", ["--bank", str(tmp_path / "v/vocabulary.eqb"), "--query", str(tmp_path / "v/answer.eqg")])
    assert (tmp_path / "v/vocabulary.eqb").read_bytes() == (tmp_path / "w/vocabulary.eqb").read_bytes()
    assert b.one((tmp_path / "w/answer.png").read_bytes()) == a
    assert b.one((tmp_path / "v/source.png").read_bytes()) == a
    assert (
        hashlib.sha256(a.rgba).digest()
        == hashlib.sha256(b.one((tmp_path / "v/answer.png").read_bytes()).rgba).digest()
    )
