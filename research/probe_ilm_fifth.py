"""Isolated source and installed relation indexes. A real image is provided in a temporary directory."""

import sys
import site
import json
from pathlib import Path
from hashlib import sha256
from PIL import Image

ROOT = Path(sys.argv[1]).resolve()
TREE = Path(sys.argv[2]).resolve()
assert sys.flags.isolated and not Path.cwd().is_relative_to(TREE)
assert ROOT == TREE or not ROOT.is_relative_to(TREE)
sys.path[:0] = [str(ROOT), site.getusersitepackages()]
violations = []


def guard(name, args):
    if name == "open" and isinstance(args[0], str) and ROOT != TREE:
        if Path(args[0]).resolve().is_relative_to(TREE):
            violations.append("source")
            raise RuntimeError("Repository opened")
    if name == "socket.connect":
        violations.append("network")
        raise RuntimeError("Network connection")


sys.addaudithook(guard)
import equisymbol as eq  # noqa: E402


def rejected(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("Invalid operation succeeded")


def h(value):
    return sha256(value).hexdigest()


def mark(k):
    im = Image.new("RGBA", (19, 23), (242, 243, 241, 255))
    for j in range(16):
        for x in (0, 1):
            im.putpixel((2 + x + (j * k) % 13, 3 + j), (k * 6, 14, 9, 250))
    return eq.Glyph.from_image(im)


def run():
    from equisymbol.choices import GlyphBank
    from equisymbol import compact, relations
    from dataclasses import asdict
    import torch

    assert Path(eq.__file__).resolve().is_relative_to(ROOT) and torch.get_num_threads() == 1
    model = eq.ILM()
    mark1 = mark(2)
    mark2 = mark(5)
    book = eq.Document((Path(sys.argv[3]) / "book.png").read_bytes(), model=model).tape
    assert book.projection.text is None
    ref = model.stream("雨水水明", mark1, " ")
    query = model.stream(eq.Pieces.native(model.stream("明水雨").projection.tokens()), mark2, " ")
    body = dict(source=ref.fingerprint, query=query.fingerprint, photo=book.fingerprint)
    for name, call in (
        ("relation", relations.alphabet),
        ("scaled", compact.alphabet),
        ("fold", lambda x: relations.alphabet(x, fold=True)),
    ):
        idx = call(ref)
        result = idx.align(query.blind())
        assert result.hits[-1] is None
        assert [r.position for r in result.hits[:3]] == [3, 1, 0]
        assert result.hits[1].other == 2 and result.hits[1].gap == 0
        assert not relations.Gate(-1, 0).accepts(result.hits[1])
        sample = idx.align(model.stream(eq.Folio(book.cells[:64])))
        assert result.original(3).visual.cells == (mark2,)
        body[name] = dict(
            hits=[asdict(x) if x else None for x in result.hits],
            photo=[asdict(x) if x else None for x in sample.hits],
            vector_bytes=idx.vector_bytes,
        )
    assert [body[k]["vector_bytes"] for k in ("relation", "fold")] == [64 * 4 * 5] * 2
    assert body["scaled"]["vector_bytes"] == 5 * 132
    assert h(relations.DEFAULT[0].read_bytes()) == relations.DEFAULT[1]
    rejected(lambda: relations.encoder((relations.DEFAULT[0], "1" * 64)))
    bank = GlyphBank([(b"a", mark1), (b"b", mark1)])
    seen = eq.Folio((mark1, mark2, mark1))
    pkt = bank.pack(seen, [1, None, 0])
    assert bank.resolve(seen, pkt) == (b"b", None, b"a")
    rejected(lambda: bank.resolve(eq.Folio((mark1, mark2, mark2)), pkt))
    body.update(bank=h(pkt), default=relations.DEFAULT[1], blocked=violations)
    assert not violations
    return body


print(json.dumps(run(), allow_nan=False))
