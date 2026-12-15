"""Public model contracts and training compatibility without any held answers."""

from hashlib import sha256
import pytest
from PIL import Image
from equisymbol import ILM, Glyph, reader, READERS, restore, challenge
from equisymbol.exchange import FILE, SHA256


def test_explicit_only():
    with pytest.raises(ValueError):
        reader("auto")
    with pytest.raises(TypeError):
        reader("budget", reader=1)
    with pytest.raises(ValueError):
        restore(FILE, SHA256, prediction=True)
    with pytest.raises(TypeError):
        restore(FILE, SHA256, prediction="auto")
    with pytest.raises(ValueError):
        restore(FILE, "f" * 64)
    assert len(set(READERS)) == 7


def test_same_tape():
    bare = ILM()
    picture = Glyph.from_image(Image.new("RGBA", (13, 12), (25, 20, 12, 109)))
    shared = bare.stream(picture)
    for name in READERS:
        model = reader(name, layer=bare.input)
        page = model.page(shared)
        assert page.tape is shared
        response = page.read("where?")
        assert response.projection.text is None
        assert response.visual == shared.visual == response.copy.apply(shared).visual
        assert response.visual.cells[0].rgba == picture.rgba


def test_warm_start(tmp_path):
    from equisymbol.learning import adapt, learner
    import torch

    torch.set_num_threads(1)
    for name in ("effect", "detached", "exchange", "original", "more", "together", "scratch"):
        run = learner(name)
        assert run.steps == 0 and not run.net.target.training
        assert all(
            torch.equal(a, b)
            for a, b in zip(run.net.reader.parameters(), run.net.target.parameters(), strict=True)
        )
    with pytest.raises(ValueError):
        learner("budget")
    run = learner("exchange")
    raw = run.export()
    dest = tmp_path / "initial.safetensors"
    dest.write_bytes(raw)
    assert adapt(dest, sha256(raw).hexdigest()).export() == raw
    assert (
        reader("exchange").read("?", "天").visual
        == restore(dest, sha256(raw).hexdigest()).read("?", "天").visual
    )


def test_paired_update():
    from equisymbol.learning import learner
    import torch

    torch.set_num_threads(1)
    d = [Glyph.from_image(Image.new("RGB", (j, 19), "navy")) for j in (13, 14, 15, 16)]
    case = challenge(
        ILM(),
        "Paris to Lyon at noon",
        ["From?", "To?"],
        [(0, 5), (9, 13)],
        d,
        distractors=[(6, 8), (17, 21)],
    )
    run = learner("exchange")
    stats = run.step(run.prepare(case.pairs))
    assert stats["examples"] == 2 and stats["answers"] == 4
    assert stats["reader_grad"] > 0 and stats["head_grad"] > 0
