"""A page choice survives a question. Only a short-lived index may survive a new one."""

from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from equisymbol.document_eye import open_pdf, pages, room, spread_index
import ilm_client as cli


def pdf(*colors):
    photos = [Image.new("RGB", (160, 192), x) for x in colors]
    buf = BytesIO()
    photos[0].save(buf, "PDF", save_all=True, append_images=photos[1:])
    return buf.getvalue()


def test_combine_page_and_spread(monkeypatch):
    usage = []
    t = [0.0]

    @contextmanager
    def lease(encoder, *, serial):
        yield encoder, {}

    def encode(rgb, *, query):
        z = np.zeros(2048, np.float32)
        k = int(np.argmax(rgb.getpixel((0, 0))))
        z[:2] = [(3, 2), (3, 2), (3, -2)][k] if not query else (1, 0)
        usage.append(query)
        return z / np.linalg.norm(z), {}

    monkeypatch.setattr(open_pdf, "monotonic", lambda: t[0])
    monkeypatch.setattr(open_pdf, "staging", lease)
    encoder = spread_index.Directory(NS(encode=encode))
    net = NS(
        eye=NS(question=lambda q: NS(picture=Image.new("RGB", (65, 85), q))),
        writer=None,
    )
    space = room.Workspace(net, uploaded=encoder)
    src = pdf("red", "green", "blue")
    _, a = space._choose("orange", src, {})
    assert a["number"] == 1 and usage == [False] * 3 + [True]
    two, m = space._choose("orange", src, dict(spread="two"))
    assert m["numbers"] == [1, 2] and m["rank"]["reused"]
    pair, n = space._choose("orange", src, dict(spread="pair"))
    assert n["numbers"] == [1, 3] and n["rank"]["reused"] and n["rank"]["ties"] == 2
    assert pages.identity(pair) != pages.identity(two)
    assert usage == [False] * 3 + [True] * 3
    t[0] += 121
    _, a = space._choose("orange", src, dict(spread="pair"))
    assert not a["rank"]["reused"]
    _, a = space._choose("orange", pdf("red", "blue", "green"), dict(spread="pair"))
    assert not a["rank"]["reused"]
    assert a["numbers"] == [1, 2] and usage.count(False) == 9
    with pytest.raises(ValueError):
        space._choose("orange", pdf("red"), dict(spread="two"))
    assert encoder.cached is None
    with pytest.raises(ValueError):
        space._choose("orange", src, dict(page=1, spread=[2, 3]))
    expected, m = space._choose("orange", src, dict(spread=[3, 1]))
    assert pages.identity(expected) == n["rgb"] and m["sheets"] == n["sheets"]
    assert not m["rank"] and usage.count(False) == 9


def test_local_manual():
    p, q = Image.new("RGB", (30, 40), "red"), Image.new("RGB", (30, 40), "blue")
    book = NS(
        identities=list(map(pages.identity, [p, q])),
        directory=dict(source_sha256="a" * 64),
        page=lambda n: NS(key=book.identities[n], picture=[p, q][n]),
    )
    room0 = NS(volumes={"P": book})
    a, b = spread_index.choose(
        None, room0, None, "?", None, dict(book="P", spread=[2, 1])
    )
    assert b["rgb"] == pages.identity(a) and b["numbers"] == [1, 2] and b["book"] == "P"
    for spec in (
        {"book": None, "spread": [1, 2]},
        {"book": "P", "spread": "two"},
        {"book": "P", "spread": [1, 5]},
    ):
        with pytest.raises(ValueError):
            spread_index.choose(None, room0, None, "?", None, spec)
    p.putpixel((1, 1), (0, 0, 255))
    with pytest.raises(ArithmeticError):
        spread_index.choose(None, room0, None, "?", None, dict(book="P", spread=[1, 2]))


def test_reader_scope_and_command(monkeypatch, tmp_path):
    client = cli.Reader()
    src = pdf("red", "green", "blue")
    monkeypatch.setattr(client, "_turn", lambda obj, pdf: (obj["scope"], pdf))
    assert client.ask("test", document=src, spread="two") == ({"spread": "two"}, src)
    assert client.ask("test", book="P", spread=[3, 2]) == (
        {"book": "P", "spread": [3, 2]},
        None,
    )
    for bad in ([1, True], [1, 1], [1, 0], [1], "pdf"):
        with pytest.raises(ValueError):
            client.ask("x", document=src, spread=bad)
    with pytest.raises(ValueError):
        client.ask("x", document=src, spread="pair", page=1)
    with pytest.raises(ValueError):
        client.ask("x", book="P", spread="pair")
    path = tmp_path / "work.pdf"
    path.write_bytes(src)
    calls = []

    def ask(*a, **kw):
        calls.append(kw)
        return NS(complete=True, summary=lambda: {})

    monkeypatch.setattr(client, "ask", ask)
    monkeypatch.setattr(cli, "Reader", lambda *a: client)
    assert cli.main(["question", "--document", str(path), "--pages", "2", "3"]) == 0
    assert calls[-1]["spread"] == [2, 3]
