from types import SimpleNamespace
import numpy as np
import pytest
import torch
from equisymbol.visual_dialogue import answer_region as r, region_learning as m
from equisymbol.visual_dialogue import prompt


def test_pixel_centres_and_areas():
    for size, hw in [
        ((7, 3), (3, 2)),
        ((71, 1), (1, 4)),
        ((10, 11), (3, 7)),
        ((19, 19), (1, 1)),
    ]:
        w, h = size
        labels = np.arange(np.prod(hw)).reshape(hw)
        full = r.expand(labels, size)
        for row in range(h):
            for col in range(w):
                i = int((row + 0.5) * hw[0] / h)
                j = int((col + 0.5) * hw[1] / w)
                assert full[row, col] == labels[i, j]
        ink = full % 3 == 0
        ink[0, 0] = not ink[0, 0]
        actual = r.occupancy(ink, hw)
        for i, y in enumerate(actual.flat):
            assert np.mean(ink[full == i]) == y
    with pytest.raises(ValueError):
        r.occupancy(np.ones((1, 2), bool), (1, 3))


def test_fixed_energy_and_stability():
    rng = np.random.default_rng(882)
    b = rng.normal(size=(7, 9)) * 1.5
    for coupled in [True, False]:
        out = r.equilibrium(b, coupled)
        p = out.probability
        assert out.residual < 1.0e-11
        np.testing.assert_allclose(
            np.log(p / (1 - p)) - b,
            (r.GAIN if coupled else 0) * r.coupling(2 * p - 1),
            atol=1e-10,
        )
        new = r.equilibrium(b + rng.uniform(-0.01, 0.01, b.shape), coupled)
        assert np.max(abs(new.probability - p)) <= 0.01000001
        assert np.array_equal(
            new.mask[abs(p - 0.5) > 0.01], out.mask[abs(p - 0.5) > 0.01]
        )
    tied = r.equilibrium(np.zeros((1, 1)))
    assert tied.mask.all() and tied.ambiguous.all()
    assert r.equilibrium([[2000.0, -3000.0]]).mask.tolist() == [[True, False]]
    with pytest.raises(ValueError):
        r.equilibrium([[np.inf]])


def data():
    gen = np.random.default_rng(13)
    return [
        (gen.normal(size=(2, h * w, r.HEADS)).astype(np.float16), gen.random((h, w)))
        for h, w in [(3, 4), (1, 5), (1, 1), (2, 7), (6, 1)]
    ]


def test_folded_fields_masked_training_and_gradient():
    rows = data()
    blk = m.Batch.collect(rows, "cpu", slots=15)
    mu, sd = blk.normalize()
    u, v = np.concatenate([x for x, _ in rows], axis=1).astype(np.float64)
    both = np.stack((u, v, v - u))
    np.testing.assert_allclose(mu.numpy(), both.mean(1))
    np.testing.assert_allclose(sd.numpy(), both.std(1))
    blk.geometry = blk.geometry.double()
    uv = blk.signal.double().unbind(1)
    for arm in r.ARMS:
        coeff = torch.linspace(
            -0.02, 0.02, r.length(arm), dtype=torch.float64, requires_grad=True
        )
        raw = m.local_field(coeff, arm, blk, uv, (mu, sd))
        w = m.unfold(coeff, arm, (mu, sd)).detach().numpy()
        for j, (x, y) in enumerate(rows):
            b = r.evidence(x, y.shape, w, arm)
            np.testing.assert_allclose(
                b, raw[j, : y.size].detach().numpy().reshape(y.shape), atol=1e-7
            )
            np.testing.assert_allclose(
                blk.local[j, : y.size].reshape(y.shape).numpy(),
                r.GAIN * r.coupling(y * 2 - 1),
                atol=1e-7,
            )
            u, v = x.astype(float)
            features = r.position(y.shape).reshape(y.size, 5)
            if arm != "position":
                a = int(arm == "after")
                front = ((u, v)[a] - mu[a].numpy()) / sd[a].numpy()
                if arm in ("paired", "independent"):
                    rest = (v - u - mu[2].numpy()) / sd[2].numpy()
                else:
                    matrix = front.reshape(*y.shape, -1)
                    rest = front.copy()
                    for t in range(y.size):
                        i, k = divmod(t, y.shape[1])
                        rest[t] -= matrix[
                            max(i - 1, 0) : i + 2, max(k - 1, 0) : k + 2
                        ].mean((0, 1))
                features = np.column_stack((features, front, rest))
            expected = torch.as_tensor(features) @ coeff
            np.testing.assert_allclose(b.ravel(), expected.detach().numpy(), atol=2e-10)
            grad = torch.autograd.grad(
                raw[j, : y.size].sum(), coeff, retain_graph=True
            )[0]
            torch.testing.assert_close(
                grad,
                torch.autograd.grad(expected.sum(), coeff)[0],
                atol=2e-7,
                rtol=1e-8,
            )


def test_all_fits_determinism_and_final_microbatch(monkeypatch):
    monkeypatch.setattr(m, "BATCH", 3)
    blk = m.Batch.collect(data(), "cpu", slots=15)
    a, log = m.train(blk)
    b, again = m.train(blk)
    assert log == again and log[-1]["updates"] == 20 and log[-1]["rate"] == 0.0001
    assert all(np.array_equal(a[k], b[k]) for k in r.ARMS)
    assert not np.array_equal(a["paired"], a["independent"])
    assert log[-1]["loss"]["paired"] < log[0]["loss"]["paired"]


def test_hook_observes_first_image_only_and_detaches(monkeypatch):
    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 0
            self.q_norm = torch.nn.Identity()
            self.k_norm = torch.nn.Identity()
            self.scaling = 1

        def forward(self, x, position_embeddings):
            return self.q_norm(x) * self.k_norm(x)

    a = Attn()
    model = SimpleNamespace(
        language_model=SimpleNamespace(layers=[SimpleNamespace(self_attn=a)])
    )
    net = SimpleNamespace(
        model=model, config=SimpleNamespace(vision_end_token_id=11), training=False
    )

    def samples(q, k, c, s, i, n, scale):
        assert (i, n) == (1, 3)
        return torch.stack(
            [q[0, i + n].expand(3, r.HEADS), q[0, -1].expand(3, r.HEADS)]
        )

    monkeypatch.setattr(r.field, "sample_logits", samples)
    pic = prompt.IMAGE_ID
    req = prompt.Prompt(
        (4, pic, pic, pic, 11, 3, pic, pic, 11, 6),
        (prompt.Plane(None, (1, 2, 6)), prompt.Plane(None, (1, 4, 2))),
    )

    def write(net, requests, *, inspect, **kwargs):
        values = torch.arange(10.0).view(1, 10, 1)
        a(values, position_embeddings=(1, 1))
        inspect(0, None)
        assert not a._forward_hooks and not a.q_norm._forward_hooks
        a(values[:, :1], position_embeddings=(1, 1))
        inspect(1, None)
        return ["done"]

    monkeypatch.setattr(r.ink_writer, "write", write)
    ans, obs, hw = r.scan(net, req)
    assert ans == "done" and hw == (1, 3) and obs.dtype == np.float16
    assert (obs[0] == 4).all() and (obs[1] == 9).all()

    def boom(*args, **kwargs):
        raise RuntimeError()

    monkeypatch.setattr(r.ink_writer, "write", boom)
    with pytest.raises(RuntimeError):
        r.scan(net, req)
    assert not a._forward_hooks and not a.k_norm._forward_hooks
