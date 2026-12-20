"""Exercise the actual transformer modules, including the first-image-only restriction."""

import math
import torch
import pytest
from equisymbol.visual_dialogue import lookback as lm, network, prompt
from research.follow_ink import learning as l


def tiny():
    from test_visual_trace import tiny as build
    from transformers import Qwen3VLModel

    cfg = build().config
    cfg.text_config.num_hidden_layers = 28
    return Qwen3VLModel(cfg).eval().requires_grad_(False)


def scene(n=4):
    ask = (151652,) + (prompt.IMAGE_ID,) * n + (151653, 47, 58)
    image = prompt.Plane(torch.randn(4 * n, 1536), (1, 2, n * 2))
    p = prompt.Prompt(ask, (image,))
    r = dict(
        student=dict(ids=list(p.ids), planes=[dict(n=n)]),
        y=[20, 21, prompt.END],
        locations=[[[0, 0.8], [1, 0.2]], [[n - 1, 1.0]]],
    )
    return p, r


def test_masks_do_not_change_visual_evidence():
    torch.manual_seed(1200393)
    a = lm.Look(4, 8)
    x = torch.randn(2, 8, 4, requires_grad=True)
    memory = a.store(x, [(2, 5), (0, 7)])
    assert memory.values.shape == (2, 7, 4) and not memory.values.requires_grad
    assert memory.values[0, :3].square().mean() == pytest.approx(1.0)
    h = torch.randn(2, 2, 4)
    same, view = a.act(h, memory)
    assert torch.equal(same, h)
    assert torch.count_nonzero(view.probabilities[0, :, 3:]) == 0
    z = x.detach().clone()
    z[0, 5:] = 1e4
    z[1, -1] = 1e5
    assert torch.equal(memory.values, a.store(z, [(2, 5), (0, 7)]).values)
    single = a.store(x[:1], [(2, 5)])
    assert torch.allclose(
        view.probabilities[0, :, :3], a(h[:1], single).probabilities[0], atol=1e-6
    )
    assert torch.equal(a(h, memory).feature, view.probabilities @ memory.values)
    one = a.store(x, [(0, 1), (5, 6)])
    assert torch.equal(one.values, torch.zeros_like(one.values))


def test_width_and_support_validation():
    _, r = scene()
    ix = l.positions([r], 12, "cpu")
    assert ix.emit.tolist() == [7, 8, 9] and ix.content.tolist() == [
        [True, True, False]
    ]
    assert not ix.teacher[0, 2].any()
    with pytest.raises(ValueError):
        l.positions([r], 9, "cpu")
    for dist in ([[1, 0.3]], [[4, 1]], [[1, 0.4], [1, 0.6]], [[-1, 1]]):
        with pytest.raises(ValueError):
            l.positions([dict(r, locations=[dist, dist])], 12, "cpu")
    with pytest.raises(ValueError):
        lm.span([prompt.IMAGE_ID] * 4, 3)
    assert l.rate(50, 1000) == pytest.approx(2e-4)
    assert l.rate(1000, 1000) == pytest.approx(2e-5)


def test_bind_real_decisions_causal_and_gradient():
    trunk = tiny()
    update, _ = l.create(trunk)
    p, r = scene()
    q, t = scene(6)
    t = dict(t, y=[25, prompt.END], locations=[[[1, 1.0]]])
    rows = [r, t]
    yy = [r["y"], t["y"]]
    full, lens, _ = prompt.batch(trunk, [p, q], completion=yy, pad_to=8, device="cpu")
    x = network.encode(trunk, full)
    pos = full["position_ids"]
    idx = l.positions(rows, x.size(1), "cpu")
    before, v, m = l.complete(trunk, update, x, pos, idx)
    base = network.full(trunk, full).last_hidden_state
    assert torch.equal(before, base)
    terms = l.losses(trunk, update, rows, x, pos)
    assert torch.isfinite(terms).all()
    (terms[0] + 0.1 * (terms[1] + terms[2])).backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in update.parameters()
    )
    for component in (update.look.query, update.look.key, update.look.write):
        assert component.weight.grad.abs().sum() > 0
    with torch.no_grad():
        update.look.write.weight.normal_(std=0.03)
        for branch in update.writer.deltas.values():
            branch.expand.normal_(std=0.001)
    changed, att, bank = l.complete(trunk, update, x, pos, idx)
    assert not torch.equal(changed[0, lens[0] - 1], before[0, lens[0] - 1])
    swap, _, _ = prompt.batch(
        trunk, [p, q], completion=[[33, 44, prompt.END], t["y"]], pad_to=8, device="cpu"
    )
    xp = network.encode(trunk, swap)
    perturbed, w, mem = l.complete(trunk, update, xp, pos, idx)
    assert torch.equal(perturbed[0, : lens[0]], changed[0, : lens[0]])
    assert torch.equal(mem.values, bank.values)
    assert torch.equal(w.probabilities[:, 0], att.probabilities[:, 0])
    # Same real transformer with a cache and different lengths, then real callbacks.
    update.eval()
    route = update.observe([p, q])
    with torch.inference_mode(), route.apply_to(trunk):
        args, _, _ = prompt.batch(trunk, [p, q], device="cpu", pad_left=True)
        out = trunk(**args, use_cache=True)
        expected = changed[torch.arange(2), torch.tensor(lens) - 1]
        torch.testing.assert_close(
            out.last_hidden_state[:, -1], expected, atol=1e-4, rtol=1e-4
        )
        args = network.next_input(
            args["attention_mask"], args["position_ids"], torch.tensor([[20], [25]])
        )
        nxt = trunk(**args, past_key_values=out.past_key_values, use_cache=True)
        torch.testing.assert_close(
            nxt.last_hidden_state[:, -1],
            changed[torch.arange(2), torch.tensor(lens)],
            atol=1e-4,
            rtol=1e-4,
        )
    ledgers = route.traces([2, 2])
    assert [s.shape for s in ledgers] == [(2, 4), (2, 6)]
    for j, vv in enumerate(ledgers):
        assert math.isclose(float(vv.sum()), 2.0, abs_tol=1e-5)
        torch.testing.assert_close(
            torch.from_numpy(vv),
            att.probabilities[j, :2, : vv.shape[1]],
            atol=1e-5,
            rtol=1e-5,
        )
    assert route.memory is None and not update.writer.in_use
    with pytest.raises(RuntimeError), torch.inference_mode(), route.apply_to(trunk):
        pass
    assert not trunk.language_model.layers[lm.LOOK]._forward_pre_hooks
