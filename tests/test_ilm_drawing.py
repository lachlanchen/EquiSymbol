"""Program scoring from one row of arbitrary physical glyphs."""

from math import log
from types import SimpleNamespace

import pytest
import torch
from equisymbol import drawing as d

p = d.motor


def setup(kind=d.shapes.Shared):
    torch.manual_seed(509)
    bank = torch.randint(256, (519, 256), dtype=torch.uint8)
    cfg = p.Configuration(
        page=p.Page(channels=12, heads=2, hidden=56, depth=1, groups=10),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=12,
        distance=8,
    )
    w = p.Writer(cfg, canvas=kind(bank)).eval()
    px = torch.rand(2, 8, 384)
    roles = torch.zeros(2, 8, dtype=torch.long)
    roles[:, 0] = 1
    return w, px, roles


@pytest.mark.parametrize("kind", [d.shapes.Shared, d.shapes.Dense])
@torch.inference_mode()
def test_step_by_step(kind):
    w, x, r = setup(kind)
    memory = w.encode(x, r)
    targets = [[1, 263, 518, 1, 260, 250], []]
    cost, e = d.score_memory(w, memory, targets, verify=True)
    assert e["checked"] == 6 and e["bits"] < 0.0001
    assert len(cost[1].ink) == 0 and len(cost[1].action) == 1
    # Build the ordinary recurrent histories independently and replay cache entries.
    event = torch.full((2, 7), p.HALT)
    event[0, :6] = p.DRAW
    zero = torch.zeros_like(event)
    y = torch.tensor([targets[0] + [0], [0] * 7])
    visual = p.display((x[:, :, 128:] * 255).round().byte(), w.paint.bank[y], event, zero, zero).shift()
    past = None
    for t in range(7):
        h, past = w.decode(memory, visual.at(t), past=past, cache=True)
        action = w.verbs(memory, h).double().log_softmax(-1)
        picture = w.paint.log_distribution(w.stroke(h[:, 0]))
        for i, prog in enumerate(targets):
            if t <= len(prog):
                assert cost[i].action[t] == pytest.approx(
                    float(-action[i, 0, event[i, t]]) / log(2), abs=1e-5
                )
            if t < len(prog):
                assert cost[i].ink[t] == pytest.approx(float(-picture[i, prog[t]]) / log(2), abs=1e-5)
    diff, _ = d.score_memory(w, memory, [targets[0][:-1] + [16], []])
    assert diff[0].ink[:-1] == cost[0].ink[:-1] and diff[0].action[:-1] == cost[0].action[:-1]
    assert diff[0].action[-1] != cost[0].action[-1]
    assert cost[1] == diff[1]
    empty, _ = d.score_memory(w, memory, [[], []], verify=True)
    assert empty[1].bits == pytest.approx(cost[1].bits)


@torch.inference_mode()
def test_surface_program(monkeypatch):
    w, x, r = setup()
    observed = d.native.View(x[:1], r[:1])
    monkeypatch.setattr(d.native, "observe", lambda eye, pages, device: observed)
    api = d.DrawLaw(
        SimpleNamespace(writer=SimpleNamespace(writer=SimpleNamespace(model=w, camera=None)))
    )

    def folio(i):
        return d.Folio((d.native.square(w.paint.bank[i].numpy().tobytes()),))

    value = api.score(folio(307), folio(518), passage=folio(0))
    assert value == d.score_memory(w, w.encode(x[:1], r[:1]), [[518]])[0][0]
    with pytest.raises(d.MissingPicture):
        api.score(folio(1), d.Folio((d.native.square(bytes(256)),)))
    for bad in ([[True], []], [[519], []], [[-1], []], [[], [2] * 12], [[]], []):
        with pytest.raises(ValueError):
            d.score_memory(w, w.encode(x, r), bad)
    with pytest.raises(ValueError):
        d.score_memory(w.train(), w.encode(x, r), [[], []])
