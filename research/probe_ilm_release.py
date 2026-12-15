"""Isolated source and installed-document exercises. A real image is provided in a temporary directory."""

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


def record(a):
    return dict(
        visual=a.visual.fingerprint,
        strip=h(a.png()),
        packet=h(a.copy.packet),
        stop=a.stop,
        coordinates=[v["position"] for v in a.origin],
        score=a.score,
        text=a.projection.text,
    )


def run():
    from dataclasses import asdict

    assert Path(eq.__file__).resolve().is_relative_to(ROOT)
    assert "torch" not in sys.modules
    model = eq.ILM()
    text = model.stream("风日水木")
    reference = model.stream(text, mark(2), " ")
    coded = eq.Pieces.native(text.projection.tokens())
    query = model.stream(coded, mark(3), " ")
    assert len(reference) == len(query) == 6 and text.fingerprint == model.stream(coded).fingerprint
    photo = eq.Document((Path(sys.argv[3]) / "book.png").read_bytes(), model=model).tape
    assert photo.projection.text is None and "torch" not in sys.modules
    from equisymbol.impressions import Impressions, Trainer
    from equisymbol.alphabet import DEFAULT, Gate, Alphabet, alphabet
    import torch

    assert torch.get_num_threads() == 1
    examples = Impressions(reference, query)
    assert examples.counts == (1, 1, 1, 1, 2)
    train = Trainer(initial=DEFAULT, seed=7, arm="predict")
    enc = train.snapshot()
    warm = train.update(examples)
    p = train.save(Path.cwd() / "result.safetensors")
    assert p[1] == h(p[0].read_bytes())
    next_course = Trainer(initial=p)
    assert next_course.update(examples, batch=2)["step"] == 1
    check = alphabet(reference, query, checkpoint=p)
    assert check.align(query).hits == Alphabet(train.snapshot(), reference, query).align(query).hits
    rejected(lambda: alphabet(reference, checkpoint=(p[0], "f" * 64)))
    gate = Gate(-2.0, 0.0)
    checks = {}
    for mode, flag in [("bytes", True), ("float", False)]:
        index = (
            alphabet(reference, query, compact=flag)
            if DEFAULT
            else Alphabet(enc, reference, query, compact=flag)
        )
        f = index.align(query.blind())
        assert f.hits[-1] is None and f.candidate(5) is None
        assert [(d.position, d.view) for d in f.hits[:-1]] == [(i, int(i == 4)) for i in range(5)]
        assert f.original(4).visual.cells[0].rgba == mark(3).rgba
        assert f.candidate(4).visual.cells[0].rgba == mark(2).rgba
        assert f.candidate(4, witness=True).visual.cells[0].rgba == mark(3).rgba
        assert f.visual(gate).fingerprint == reference.fingerprint
        assert f.projection(gate).cells[:4] == tuple("风日水木")
        assert f.projection(gate).tokens() is None
        synthetic = eq.Document(f.visual(gate), model=model)
        reply = synthetic.quote(4, 5)
        assert reply.copy.apply(synthetic.tape).visual == reply.visual
        assert reply.projection.text is None and reply.visual.cells[0].rgba == mark(2).rgba
        collision = Alphabet(enc, model.stream(mark(3), mark(3)), compact=flag).align(query)
        assert collision.hits[4].gap == 0 and collision.visual(gate).cells == query.cells
        real = index.align(photo)
        never = Gate(float("inf"), float("inf"))
        assert real.visual(never).fingerprint == photo.fingerprint
        assert real.return_at(0, never).origin == real.original(0).origin
        checks[mode] = dict(
            hits=[asdict(v) if v else None for v in f.hits],
            matched=record(f.candidate(4)),
            input=record(f.original(4)),
            pixels=record(reply),
            points=photo.fingerprint,
            accepted=sum(gate.accepts(x) for x in f.hits),
            photo_positions=len(real.hits),
            photo_ink=sum(x is not None for x in real.hits),
            anonymous=record(real.original(0)),
            vector_bytes=index.vector_bytes,
        )
    assert not violations
    return dict(
        transport=checks,
        pin=p[1],
        stats=warm,
        default=DEFAULT[1] if DEFAULT else None,
        violations=violations,
        dry_before_torch=True,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
