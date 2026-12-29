from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from equisymbol.document_eye import loan as api

PDF = sha256(b"paper").hexdigest()
RGB = tuple(sha256(bytes([k])).hexdigest() for k in range(2))


def chart(images=RGB, shift=0):
    v = np.eye(2, api.embedding.WIDTH, shift, dtype=np.float32)
    return api.routes.Frames(tuple(images), v)


def test_concurrent_commit_and_authentication(tmp_path):
    tmp_path.chmod(0o700)
    path = api.save(tmp_path, PDF, chart())
    assert api.save(tmp_path, PDF, chart()) == path
    assert path.stat().st_mode & 0o077 == 0
    assert np.array_equal(api.read(path, PDF, RGB).vectors, chart().vectors)
    with pytest.raises(ValueError):
        api.read(path, PDF, RGB[::-1])
    with pytest.raises(ValueError):
        api.read(path, "0" * 64, RGB)
    with pytest.raises(ValueError):
        api.save(tmp_path, PDF, chart(shift=1))
    data = path.read_bytes()
    for wrong in (data[:-1], data[:236] + bytes([data[236] ^ 1]) + data[237:]):
        path.write_bytes(wrong)
        with pytest.raises(ValueError):
            api.read(path, PDF, RGB)
    alias = tmp_path / "hard"
    alias.symlink_to(path)
    with pytest.raises(ValueError):
        api.read(alias, PDF, RGB)


def test_check_geometry_and_norm():
    for wrong in ("", None, "0", "0123", "Ä" * 64, "A" * 64, " " * 64):
        with pytest.raises(ValueError):
            api.bytes_key(wrong)
    with pytest.raises(ValueError):
        api.header(PDF, ())
    with pytest.raises(ValueError):
        api.routes.Frames(RGB, np.zeros((2, 2048), np.float32))


def test_only_the_pages_are_encoded_and_only_once(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    images = [Image.new("RGB", (32, 32), v) for v in (0, 56)]
    ids = tuple(map(api.pages.identity, images))
    calls = []

    def project(im, query):
        assert not query
        calls.append(api.pages.identity(im))
        return chart().vectors[ids.index(api.pages.identity(im))], {}

    book = SimpleNamespace(data=b"paper", identities=ids)
    enc = SimpleNamespace(encode=project)
    monkeypatch.setattr(api.library, "reopen", lambda data, i: images[i])
    api.restore(book, enc, tmp_path)
    api.restore(book, enc, tmp_path)
    assert tuple(calls) == ids
    images.reverse()
    with pytest.raises(ValueError):
        api.build(book, enc)


def test_temporary_weights_and_config_restore_after_error():
    class Eye(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = object()
            self.proj = torch.nn.Linear(3, 4)
            self.register_buffer("scale", torch.ones(1), persistent=False)
            self.rope_deltas = None

        def forward(self, *, q, use_cache):
            self.rope_deltas = 1
            return self.proj(q) * self.scale

    host = Eye().eval().requires_grad_(False)
    before = list(host.parameters())
    temporary = api._Loan(host, torch.device("cpu"))
    x = torch.zeros((3,))
    with pytest.raises(RuntimeError):
        temporary(q=x, use_cache=False)
    with torch.inference_mode():
        expected = host(q=x, use_cache=False)
        assert torch.equal(temporary(q=x, use_cache=False), expected)
        assert host.rope_deltas is None and temporary.last["bytes"] == 68
        with pytest.raises(RuntimeError):
            temporary(q=torch.zeros((2,)), use_cache=False)
        assert list(host.parameters()) == before and host.rope_deltas is None
        with pytest.raises(RuntimeError):
            temporary(q=x, use_cache=True)


def test_typed_and_picture_routes(monkeypatch):
    book = api.Books.__new__(api.Books)
    rgb = Image.new("RGB", (4, 5))
    log = []

    def embed(media, *, query):
        assert query
        log.append(media)
        return chart().vectors[1], {}

    vol = SimpleNamespace(index=None, models={}, method="full", identities=RGB)
    book.encoder = SimpleNamespace(encode=embed)
    book.frames = chart()
    book.stamp = "v1"
    book.names = ("one",)
    book.volumes = (vol,)
    book.directory = SimpleNamespace(ends=[2])
    eye = SimpleNamespace(
        stamp=book.stamp,
        question=lambda q: SimpleNamespace(
            picture=rgb, key="ink", view=SimpleNamespace(marks=[])
        ),
    )
    monkeypatch.setattr(
        api.library, "find", lambda *a: (np.asarray([2.0, 1.0]), [0, 1], {"matches": 2})
    )
    a = book.search(eye, "Q", book="one")
    assert a.entry()["page"] == 1 and a.scores[0] == a.scores[1]
    assert book.search(eye, b"image", book="one").entry()["page"] == 2
    assert log == ["Q", rgb]
    with pytest.raises(ValueError):
        book.select(eye, rgb, method="typed")
