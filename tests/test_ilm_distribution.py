"""The lightweight public package preserves anonymous marks and optional projections."""

import json
from hashlib import sha256
import pytest

from equisymbol import TokenBridge, SpanHead, ILM, Lens, Glyph, Pieces


def test_custom_tokenizer():
    c = TokenBridge(tuple(bytes((k,)) for k in range(256)) + (None,), str.encode)
    net = ILM()
    raw = "  渡𠮷 test\n"
    t = net.stream(raw)
    assert t.fingerprint == net.stream(c.pieces(c.project(t))).fingerprint
    assert c.project(t.blind()) is None
    assert c.project(Lens(())) == ()
    for inputs in ([256], [-1], [False], [0.3]):
        with pytest.raises(ValueError):
            c.pieces(inputs)
    with pytest.raises(ValueError):
        TokenBridge((b"a",), lambda s: [0]).project(t)
    with pytest.raises(ValueError):
        TokenBridge((b"",), lambda s: [])


def test_native_roundtrip():
    bridge = TokenBridge.native()
    t = ILM().stream("A" + chr(0x20001) + "\t字")
    assert bridge.pieces(bridge.project(t)) == Pieces.native(t.projection.tokens())


def test_reader_on_unknowns():
    def decision(q, src, mode):
        assert mode == "aligned" and all(x.text is None for x in (*q.cells, *src))
        return 0, 1, 3.5

    a = Glyph(1, 1, b"\1\2\3\0", text="a")
    m = ILM(reader=SpanHead(decision))
    book = m.page(a, "river")
    old = book.read("what?")
    assert old.visual.cells[0].rgba == a.rgba and old.projection.text is None
    updated = book.replace(0, Glyph(1, 1, b"\4\3\2\0"))
    with pytest.raises(ValueError):
        old.copy.apply(updated.tape)
    assert updated.read("what?").visual != old.visual
    with pytest.raises(ValueError):
        book.inspect("what?", [0])


@pytest.mark.parametrize("fields", [(1, 1, 2), (0, 2, 3), (False, 1, 1), (0, 1, float("inf"))])
def test_invalid(fields):
    with pytest.raises(ValueError):
        ILM(reader=SpanHead(lambda *args: fields)).read("q", "s")


def test_data_manifest():
    from build_ilm import collect

    assets = collect()
    index = json.loads(assets.pop("equisymbol/manifest.json"))
    assert len(index) == len(assets)
    for key, raw in assets.items():
        assert index[key.removeprefix("equisymbol/")]["sha256"] == sha256(raw).hexdigest()
        assert ".local" not in key and "teacher.safetensors" not in key
        if key.endswith(".html"):
            assert raw.count(b"<script") == 1 and b'script type="application/json"' in raw
