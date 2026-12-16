"""Architecture and byte checks on disposable writers. No training examples needed."""

from pathlib import Path
import base64
from hashlib import sha256
import json

from safetensors.torch import save_file
import pytest
import torch

from equisymbol import revise as app
from radial import build_web_pen as web
from radial.stream_unlabelled_reader import camera

HEADER = b"\0asm\1\0\0\0"


def digest(x):
    if isinstance(x, Path):
        x = x.read_bytes()
    return sha256(x).hexdigest()


def html(raw):
    return web.html_bytes(raw, dict(display="fixture", writer=app.PEN, eye=app.EYE, sha256="0" * 64))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("local-pen")
    items = {"wasm": HEADER, "weights": bytes(app.SIZE)}
    items.update({k: b"x" for k in app.MEMBERS[2:]})
    packed = web.pack_blobs(items)
    return root, items, packed


def test_bounds(tiny):
    tmp, items, packed = tiny
    file = tmp / "mini.html"
    file.write_bytes(html(packed))
    with pytest.raises(ValueError, match="SHA-256"):
        app._read(file, "e" * 64)
    assert app._read(file, digest(file))[1] == items
    for damaged in (
        dict(packed, bytes=packed["bytes"] - 1),
        dict(packed, bytes=app.LIMIT + 1),
        dict(packed, bytes=True),
        dict(packed, files=packed["files"][:-1]),
        dict(packed, sha256="g" * 64),
        dict(packed, payload=base64.b64encode(2 * base64.b64decode(packed["payload"])).decode()),
        dict(packed, payload="---"),
        dict(packed, files=[dict(packed["files"][0], size=True), *packed["files"][1:]]),
        dict(packed, files=[dict(packed["files"][0], sha256="0" * 64), *packed["files"][1:]]),
    ):
        file.write_bytes(html(damaged))
        with pytest.raises(ValueError):
            app._read(file, digest(file))
    file.write_bytes(html(packed) * 2)
    with pytest.raises(ValueError, match="ambiguous"):
        app._read(file, digest(file))


def test_compatible(tmp_path, monkeypatch):
    def no_compiler(*args):
        raise AssertionError("Unexpected compilation")

    monkeypatch.setattr(web, "compile_kernel", no_compiler)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        net = web.small_pen.new_writer(
            web.small_pen.model.stream_whole_ink.read_pictures(web.BANK, file=web.FILES / "paint.u8")
        ).eval()
        eye = camera().eval()
    header, original = web.product(eye, net)
    assert digest(header.encode()) == app.LAYOUT
    items = dict(wasm=HEADER, weights=original, **web.inventory())
    old = tmp_path / "old.html"
    old.write_bytes(html(web.pack_blobs(items)))
    weights = tmp_path / "writer.safetensors"
    with torch.no_grad():
        net.choose.bias[2] += 1.0
    save_file(net.state_dict(), str(weights))
    with pytest.raises(ValueError):
        app.revise(old, digest(old), weights, "f" * 64)
    dest = tmp_path / "private"
    report = app.save(old, digest(old), weights, digest(weights), dest)
    saved = dest / "writer.html"
    assert report == json.loads((dest / "receipt.json").read_bytes())
    assert report["html_sha256"] == digest(saved) and report["before"] != report["after"]
    shell, after = app._read(saved, digest(saved))
    assert app._read(old, digest(old))[0] == shell
    assert after == dict(items, weights=web.product(eye, net)[1])
    assert report["writer_bytes"] == 4 * app.PEN
    with pytest.raises(FileExistsError):
        app.save(old, digest(old), weights, digest(weights), dest)
    data, record = app.revise(saved, digest(saved), weights, digest(weights))
    assert saved.read_bytes() == data and record["before"] == record["after"]


def test_bad_inputs(tiny, tmp_path):
    _, _, pack = tiny
    file = tmp_path / "mini.html"
    file.write_bytes(html(pack))
    for edit in (
        b"broken",
        file.read_bytes().replace(b'"writer":4107678', b'"writer":10'),
        file.read_bytes().replace(b'"eye":908352', b'"eye":1'),
    ):
        file.write_bytes(edit)
        with pytest.raises(ValueError):
            app.revise(file, digest(file), file, digest(file))
