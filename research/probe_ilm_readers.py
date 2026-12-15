"""Isolated source and installed-reader exercises. No corpus, network or model service."""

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
    assert "torch" not in sys.modules
    layer = eq.ILM().input
    teacher = eq.ILM(layer=layer)
    d = tuple(mark(k) for k in (2, 3, 4, 5, 6))
    source = teacher.stream("The boat left ", d[0], " at noon. 船于午间抵达北岸。")
    query = teacher.stream("When did the boat leave? 船何时离开？")
    snapshot = source.fingerprint
    assert source.projection.holes == (14,)
    result = {}
    for name in eq.READERS:
        model = eq.reader(name, layer=layer)
        page = model.page(source)
        assert page.tape is source
        out = page.read(query)
        sig = record(out)
        assert out.copy.apply(source).visual == out.visual and source.fingerprint == snapshot
        # A one-cell page removes selection as a confound for pixel transport.
        single = model.read(query, d[0])
        assert single.stop == "edge" and len(single.visual) == 1
        assert single.visual.cells[0].rgba == d[0].rgba and single.projection.text is None
        assert teacher.stream(single.sheet()).cells[0].rgba == d[0].rgba
        assert "torch" not in sys.modules
        result[name] = dict(answer=sig, sole=record(single))
    rejected(lambda: eq.reader("never"))
    model = eq.reader("exchange", layer=layer)
    rejected(lambda: model.inspect(query, source, [0]))
    assert "torch" not in sys.modules
    from equisymbol.learning import learner, adapt
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    base = "On Friday Alice brought fruit to Chen in Boston."
    qs = ("Who received fruit?", "Who brought fruit?")

    def cut(word):
        i = base.index(word)
        return (i, i + len(word))

    answers = [cut("Chen"), cut("Alice")]
    proofs = []
    student = learner("exchange", seed=5)
    for n in (2, 4):
        trial = eq.challenge(
            teacher,
            base,
            qs,
            answers,
            d[1 : n + 1],
            distractors=() if n == 2 else [cut("Friday"), cut("Boston")],
            name=f"pair{n}",
        )
        trials = trial.evaluate(model)
        assert len(trials) == 4
        index = []
        for pair in trial.pairs:
            assert pair.first.answers == pair.other.answers
            for v in (pair.first, pair.other):
                assert all(not c.text for c in (*v.question.cells, *v.source.cells))
                ((a, b),) = v.answers
                assert b == a + 1 and v.source.cells[a].rgba in [u.rgba for u in d[1:]]
                index.append([a, b, v.question.fingerprint, v.source.fingerprint])
        batch = student.prepare(trial.pairs)
        before = h(student.export(prediction=True))
        report = student.step(batch, kind="effect")
        assert report["answers"] == 4 and report["hidden"] > 0 and report["reader_grad"] > 0
        assert report["head_grad"] > 0 and h(student.export(prediction=True)) != before
        proofs.append(dict(n=n, index=index, attempts=[(record(r), v) for r, v in trials], step=report))
    exports = {}
    for enabled in (False, True):
        raw = student.export(prediction=enabled)
        p = Path(f"local{int(enabled)}.safetensors")
        p.write_bytes(raw)
        digest = h(raw)
        instance = eq.restore(p, digest, layer=layer)
        answer = record(instance.read(query, source))
        if enabled:
            forecast = instance.inspect(query, source, [0, 1, 3])
            state = h(forecast.prediction.values.detach().cpu().numpy().tobytes())
            assert forecast.reference is None
        else:
            state = None
            rejected(lambda: eq.restore(p, digest, prediction=True))
            rejected(lambda: instance.inspect(query, source, [1]))
        local = adapt(p, digest, seed=7)
        assert local.steps == 0 and local.export(prediction=enabled) == raw
        assert all(
            torch.equal(a, b)
            for a, b in zip(local.net.reader.parameters(), local.net.target.parameters(), strict=True)
        )
        assert not any(x.requires_grad for x in local.net.target.parameters())
        p.write_bytes(raw + b"x")
        rejected(lambda: eq.restore(p, digest))
        exports[str(enabled)] = dict(digest=digest, bytes=len(raw), answer=answer, state=state)
    assert exports["True"]["answer"] == exports["False"]["answer"]
    assert not violations
    return dict(
        readers=result,
        source=snapshot,
        question=query.fingerprint,
        transfers=proofs,
        exports=exports,
        access=violations,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
