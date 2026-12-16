"""Recovery must reproduce the whole serialized writer without running a browser."""

from hashlib import sha256

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from equisymbol import recover, revise
from equisymbol.model import Model
from radial import build_web_pen as web
from radial.stream_unlabelled_reader import camera


def values(records):
    return np.asarray(records, dtype="<f4").tobytes()


def test_inverse():
    digits = values([2, 0, 1])
    actual = recover._unpack(digits, values([-0.0, -8.0, 0.5]), 3)
    assert actual.numpy().tobytes() == values([-8.0, 0.5, -0.0])
    for bad in ([0, 1, 1], [0, 1, 1.5], [0, -1, 1], [0, 1, 3], [0, np.nan, 1], [0, 1]):
        with pytest.raises(ValueError):
            recover._unpack(values(bad), digits, 3)
    with pytest.raises(ValueError, match="Nonfinite"):
        recover._unpack(digits, values([np.inf, 2.0, 1.0]), 3)


def test_restore(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2771)
        eye = camera().eval()
        net = web.small_pen.new_writer(
            web.small_pen.model.stream_whole_ink.read_pictures(web.BANK, file=web.FILES / "paint.u8")
        ).eval()
    before = tmp_path / "before.safetensors"
    save_file(net.state_dict(), str(before))
    wanted = sha256(before.read_bytes()).hexdigest()
    with torch.no_grad():
        _, data = web.product(eye, net)
    items = dict(wasm=b"\0asm\1\0\0\0", weights=data, **web.inventory())
    packet = web.pack_blobs(items)
    query = tmp_path / "writer.html"
    card = dict(display="unit", writer=revise.PEN, eye=revise.EYE, sha256=wanted)
    query.write_bytes(web.html_bytes(packet, card))
    signature = sha256(query.read_bytes()).hexdigest()
    target = tmp_path / "restored.safetensors"
    with pytest.raises(ValueError, match="template SHA"):
        recover.recover(query, "0" * 64, wanted, target)
    with pytest.raises(ValueError, match="checkpoint SHA"):
        recover.recover(query, signature, "0" * 64, target)
    assert not target.exists()
    rng = torch.get_rng_state()
    receipt = recover.recover(query, signature, wanted, target)
    assert torch.equal(rng, torch.get_rng_state())
    assert receipt["writer_sha256"] == wanted and receipt["parameters"] == revise.PEN
    assert target.read_bytes() == before.read_bytes()
    assert Model.load(target, wanted).inventory()["writer"] == revise.PEN
    with pytest.raises(FileExistsError):
        recover.recover(query, signature, wanted, target)
    for patch, err in ((dict(bank=b"bad"), "assets"), (dict(weights=b"\xff" * 4 + data[4:]), "camera")):
        with pytest.raises(ValueError, match=err):
            recover._restore({**items, **patch})
