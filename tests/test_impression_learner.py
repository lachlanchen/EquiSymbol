import pytest
import torch
from PIL import Image, ImageDraw

from equisymbol import ILM, Glyph, Folio
from equisymbol.alphabet import alphabet, encoder, Alphabet
from equisymbol.impressions import Trainer, Impressions, ARMS


def marks(*sizes):
    cells = []
    for n in sizes:
        img = Image.new("RGB", (32, 32), "white")
        if n:
            ImageDraw.Draw(img).line([(2, 6), (3 * n, 1), (30, 23), (5, n * 2)], width=2, fill="black")
        cells.append(Glyph.from_image(img))
    return ILM().stream(Folio(tuple(cells)))


def test_impression_views():
    x = marks(1, 0, 3)
    e = Impressions(x, marks(1, 0, 4))
    assert e.addresses == (0, 2) and e.counts == (1, 2)
    for bad in (marks(1, 0, 1), marks(1, 2, 3), marks(3, 0, 1), marks(1)):
        with pytest.raises(ValueError):
            Impressions(x, bad)
    with pytest.raises(ValueError):
        Impressions(marks(1, 0, 0))


def test_optional_learner_and_restore(tmp_path):
    ref = marks(1, 3, 5, 7, 9)
    alt = marks(2, 4, 6, 8, 10)
    examples = Impressions(ref, alt)
    states = {}
    diagnostics = {}
    rng = torch.get_rng_state()
    for arm in ARMS:
        learner = Trainer(arm=arm)
        before = learner.snapshot()
        fixed = Alphabet(before, ref, alt, compact=True)
        with pytest.raises(ValueError):
            learner.update(examples, batch=1)
        stats = learner.update(examples)
        assert stats["step"] == 1 and set(stats["positions"]) == set(range(5))
        diagnostics[arm] = stats
        assert any(
            not torch.equal(x, y)
            for x, y in zip(before.parameters(), learner.snapshot().parameters(), strict=True)
        )
        assert [x.position for x in fixed.align(alt).hits] == list(range(5))
        file = tmp_path / (arm + ".safetensors")
        pair = learner.save(file)
        states[arm] = pair
        with pytest.raises(FileExistsError):
            learner.save(file)
        with pytest.raises(ValueError):
            encoder((file, "0" * 64))
        with torch.inference_mode():
            after = alphabet(ref, alt, checkpoint=pair)
        assert after.align(alt).hits == Alphabet(learner.snapshot(), ref, alt).align(alt).hits
        assert sum(t.numel() for t in after.encoder.parameters()) == 310224
    assert torch.equal(torch.get_rng_state(), rng)
    assert len({diagnostics[x]["alignment"] for x in ARMS}) == 1
    assert diagnostics["detached"]["prediction"] == diagnostics["predict"]["prediction"]
    assert len({states[x][1] for x in ARMS}) == 3
    more = Trainer(initial=states["predict"])
    assert more.step == 0
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            more.snapshot().parameters(), encoder(states["predict"]).parameters(), strict=True
        )
    )
    assert more.update(examples, batch=3)["step"] == 1
