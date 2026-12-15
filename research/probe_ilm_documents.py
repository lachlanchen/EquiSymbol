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
    import numpy as np

    assert Path(eq.__file__).resolve().is_relative_to(ROOT)
    assert "torch" not in sys.modules
    model = eq.shared_reader()
    paper = eq.Document((Path(sys.argv[3]) / "book.png").read_bytes(), model=model)
    f = paper.tape
    assert len(f) > 0 and f.projection.text is None
    photo = paper.read("Where is the word?")
    assert photo.copy.apply(f).visual == photo.visual and photo.projection.text is None
    assert eq.reader("effect").read("Where is the word?", f).visual == photo.visual
    scene = "河水流向大海。"
    ids = model.stream(scene).projection.tokens()
    d = eq.Document(
        "At the ferry. ",
        eq.Pieces.native(ids),
        mark(1),
        " Another ferry came from the east.",
        model=model,
    )
    positions = d.tape.projection.holes
    assert len(positions) == 1
    site = positions[0]
    assert d.tape.cells[site] == mark(1)
    original = d.quote(site, site + 1)
    assert original.projection.text is None and original.visual.cells == (mark(1),)
    assert original.copy.apply(d.tape.blind()).visual == original.visual
    long = eq.Document("b" * 99, mark(1), "界" * 41, model=model)
    r = long.quote(0, len(long.tape))
    assert isinstance(r.copy, eq.Quotation)
    assert r.visual.cells == long.tape.cells and r.copy.apply(long.tape).visual == r.visual
    questions = ["Where did the ferry come from?", "河水流向哪里？", "What happened?"]
    f0 = d.fields(questions)
    stable = []
    for q in questions:
        answer = d.read(q)
        direct = model.read(q, d.tape)
        assert (
            answer.copy == direct.copy
            and answer.visual == direct.visual
            and answer.score == direct.score
        )
        stable.append(record(answer))
    slice0 = ((0, site), (site, site + 1), (site + 1, len(d.tape)))
    rank = d.regions(slice0).rank(questions[1])
    assert rank.reply(d.tape).copy.apply(d.tape).visual == rank.reply(d.tape).visual
    changed = d.replace(site, mark(2))
    rejected(lambda: rank.reply(changed.tape))
    rejected(lambda: original.copy.apply(changed.tape))
    assert changed.tape.cells[site] == mark(2) and d.tape.cells[site] == mark(1)
    # All previous paths, including complete hidden fields, are Torch free.
    assert "torch" not in sys.modules
    blind = eq.Document(eq.Folio(tuple(mark(i) for i in range(1, 8))), model=model)
    bounds = tuple((i, i + 1) for i in range(7))
    lessons = [(blind, mark(i + 1), bounds, i) for i in range(7)]
    local, fit = eq.fit_regions(lessons)
    assert fit["objective"] < fit["initial"]
    seal = eq.export_ranker(local, "ranker.json")
    restored = eq.Ranker.load("ranker.json", seal)
    assert local == restored
    hits = 0
    for page, q, boxes, gold in lessons:
        ans = page.regions(boxes, ranker=restored).read(q)
        assert ans.projection.text is None
        hits += int(ans.origin[0]["position"] == gold)
    assert hits == len(lessons) and "torch" not in sys.modules

    from equisymbol import jepa
    import torch

    torch.set_num_threads(1)
    first = d.inspect(questions[0], positions)
    other = changed.inspect(questions[0], positions)
    assert first.reference is None and other.reference is None
    assert torch.equal(first.prediction.values, other.prediction.values)
    assert torch.equal(first.erased.values, other.erased.values)
    assert not np.array_equal(changed.fields(questions).whole, f0.whole)
    drifts = {}
    for kind in ("whole", "erased", "effect"):
        ref = jepa.encode(model.predictor, questions, d.tape, kind=kind)
        same = f0.grid(kind)
        assert ref.windows == same.windows and ref.coverage == same.coverage
        drifts[kind] = float((ref.cells - same.cells).abs().max())
        assert drifts[kind] < 0.002
    target = f0.grid("whole").regions(slice0).double().detach()
    gen = torch.Generator().manual_seed(604222)
    small = torch.randn((3, 3, 7), dtype=torch.float64, generator=gen)
    matrix = torch.randn((7, 64), dtype=torch.float64, generator=gen, requires_grad=True)
    pred = small @ matrix

    def rectangles(t):
        return torch.cat(
            [
                t[i, a] - t[i, b] - t[j, a] + t[j, b]
                for i in range(3)
                for j in range(i)
                for a in range(3)
                for b in range(a)
            ]
        )

    loss = jepa.align(pred, target)
    explicit = 1.0 - torch.nn.functional.cosine_similarity(rectangles(pred), rectangles(target), dim=0)
    grad = torch.autograd.grad(loss, matrix, retain_graph=True)[0]
    expect = torch.autograd.grad(explicit, matrix)[0]
    assert grad.abs().max() > 0 and abs((loss - explicit).item()) < 1e-12
    assert float((grad - expect).abs().max()) < 1e-12
    assert not violations and all(
        Path(m.__file__).resolve().is_relative_to(ROOT)
        for k, m in tuple(sys.modules.items())
        if k.startswith("equisymbol.") and getattr(m, "__file__", None)
    )
    return dict(
        photo=dict(cells=len(f), ink=f.fingerprint, answer=photo.visual.fingerprint),
        queries=stable,
        mask=h(first.prediction.values.cpu().numpy().tobytes()),
        grid=drifts,
        loss=loss.item(),
        gradient=float(grad.abs().max()),
        max_error=float((grad - expect).abs().max()),
        tokens=len(ids),
        unknown=original.visual.fingerprint,
        long=dict(size=len(r.visual), packet=h(r.copy.packet), ink=r.visual.fingerprint),
        fit=dict(hits=hits, pin=seal),
        ready_before_torch=True,
        access=violations,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
