import math
import unittest

import torch
from torch.nn import functional as F
from equisymbol import page_memory as m, word_displacement as r
from equisymbol.evidence_reader import EvidenceReader


def points():
    # Four runs on each page. The third has no coordinate on the first page.
    x = torch.tensor(
        [
            [
                [0.04, 0.3, 1],
                [0.16, 0.38, 1],
                [0.24, 0.1, 1],
                [0.0, 0.0, 0],
                [0.13, 0.11, 1],
                [0.0, 0.0, 0],
            ],
            [
                [0.05, -0.1, 1],
                [-0.1, -0.01, 1],
                [0.0, 0.0, 0],
                [0.07, 0.12, 1],
                [-0.5, 0.06, 1],
                [0.08, 0.04, 1],
            ],
        ],
        dtype=torch.double,
    )
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[1, -1] = False
    owner = torch.tensor([[0, 0, 1, 2, 3, 3], [0, 1, 1, 2, 2, 3]])
    return x.requires_grad_(), valid, owner


def averaged(x, valid, owner):
    w = math.pi * torch.tensor([1, 2, 4, 8], dtype=x.dtype)
    return r.summarize(m.geometry(F.pad(x, (0, 2)), w), owner, valid, 4)


def explicit(x, valid, owner, weights, rule):
    w = math.pi * torch.tensor([1, 2, 4, 8], dtype=x.dtype)
    pick = (owner[:, :, None] == torch.arange(4)) & (valid & (x[..., 2] != 0))[
        :, :, None
    ]
    amount = pick / pick.double().sum(1, keepdim=True).clamp_min(1.0)
    bias = []
    for head, (a, b) in enumerate(weights):
        u = x[..., head % 2]
        delta = u[:, None, :] + (1 if rule == "sum" else -1) * u[:, :, None]
        phase = delta[..., None] * w
        all_pairs = (a * phase.cos() + b * phase.sin()).sum(-1)
        bias.append(amount.transpose(1, 2) @ all_pairs @ amount)
    return torch.stack(bias, 1)


class Comparison(unittest.TestCase):
    def test_logits_and_gradients(self):
        torch.manual_seed(5053)
        x, valid, own = points()
        par = torch.randn((6, 2, 4), dtype=x.dtype, requires_grad=True)
        for rule in r.CONDITIONS:
            first, last = r.channels(averaged(x, valid, own), par, rule)
            a = first @ last.transpose(2, 3)
            b = explicit(x, valid, own, par, rule)
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)
            self.assertEqual(int(a[0, :, 2].count_nonzero()), 0)
            self.assertEqual(int(a[1, :, :, 3].count_nonzero()), 0)
            for p, q in zip(
                torch.autograd.grad(a.square().sum(), (par, x)),
                torch.autograd.grad(b.square().sum(), (par, x)),
                strict=True,
            ):
                torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-10)

    def test_attention_and_content_scale(self):
        torch.manual_seed(533)
        x, valid, own = points()
        keep = torch.tensor(
            [[[[True, True, True, False]]], [[[True, False, True, True]]]]
        )
        for dtype, atol in [
            (torch.float64, 5e-13),
            (torch.float32, 3e-6),
            (torch.bfloat16, 0.025),
        ]:
            q, k, v = (torch.randn((2, 4, 4, 32), dtype=dtype) for _ in range(3))
            param = torch.randn((4, 2, 4), dtype=x.dtype) * 0.3
            for rule in r.CONDITIONS:
                out = r.attend(q, k, v, keep, averaged(x, valid, own), param, rule)
                logits = (q.double() @ k.double().transpose(-2, -1)) / math.sqrt(32)
                full = logits + explicit(x, valid, own, param, rule)
                direct = full.masked_fill(~keep, -torch.inf).softmax(-1) @ v.double()
                torch.testing.assert_close(out.double(), direct, atol=atol, rtol=0.0)
            z = r.attend(
                q,
                k,
                v,
                keep,
                averaged(x, valid, own),
                torch.zeros_like(param),
                "difference",
            )
            torch.testing.assert_close(
                z,
                F.scaled_dot_product_attention(q, k, v, attn_mask=keep),
                atol=atol,
                rtol=0.0,
            )

    def test_translation(self):
        x, valid, own = points()
        y = x + x[..., 2, None] * x.new_tensor([0.11, -0.28, 0.0])
        param = torch.ones((2, 2, 4), dtype=x.dtype)

        def bias(z, arm):
            q, k = r.channels(averaged(z, valid, own), param, arm)
            return q @ k.transpose(2, 3)

        torch.testing.assert_close(
            bias(x, "difference"), bias(y, "difference"), atol=1e-12, rtol=0.0
        )
        self.assertGreater(
            float((bias(x, "sum") - bias(y, "sum")).abs().detach().max()), 1.0
        )

    def test_center_collision(self):
        x, valid, own = points()
        z = x.detach().clone()
        z[0, :2, 0] = torch.tensor([-0.5, 0.5], dtype=x.dtype)
        z[0, 2, 0] = 0
        p = x.new_zeros((2, 2, 4))
        p[0, 0, 1] = 1

        def bias():
            q, k = r.channels(averaged(z, valid, own), p, "difference")
            return float(q[0, 0, 0] @ k[0, 0, 1])

        self.assertAlmostEqual(bias(), -1)
        z[0, :2, 0] = 0
        self.assertAlmostEqual(bias(), 1)

    def test_actual_body(self):
        torch.manual_seed(73)
        base = EvidenceReader(50).requires_grad_(False).eval()
        torch.nn.init.xavier_uniform_(base.fuse.weight)
        torch.manual_seed(74)
        ref = m.PageReader(base, "page").eval()
        words = torch.tensor([[0, 5, 2, 2, 7, 9, 10, 2, 1]] * 3)
        marks = torch.tensor([[1, 4, 5, 5, 6]] * 3)
        arg = m.Scan(
            m.Field(
                words,
                marks,
                torch.randn(3, 5, 384),
                torch.rand(3, 5, 18),
                torch.tensor([[1, 4]] * 3),
            ),
            torch.randn(3, 5, 5),
            torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]] * 3),
            torch.tensor([0, 1, 0]),
            2,
        )
        arg.geometry[:, 0] = 0
        for rule in r.CONDITIONS:
            torch.manual_seed(74)
            net = r.RelativePage(base, rule).eval()
            self.assertEqual(net.layout_weights.numel(), 384)
            for k, w in ref.added().items():
                self.assertTrue(torch.equal(w, net.added()[k]))
            out = net(arg)
            torch.testing.assert_close(out, ref(arg), rtol=3e-6, atol=3e-6)
            loss = -out.log_softmax(-1)[:, 96].sum()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            g = net.layout_weights.grad
            self.assertTrue(torch.isfinite(g).all())
            self.assertTrue((g.abs().sum((1, 2, 3)) > 0).all())
            torch.nn.init.normal_(net.layout_weights)
            self.assertFalse(torch.equal(out, net(arg)))
            b = r.RelativePage(base, rule).restore(net.added())
            self.assertTrue(torch.equal(b(arg), net(arg)))
            self.assertTrue(all(p.grad is None for p in base.parameters()))
            with self.assertRaises(ValueError):
                b.restore(ref.added())

    def test_refuse(self):
        x, available, o = points()
        z = averaged(x, available, o)
        for w, s in [(torch.zeros(2, 2, 4), "free"), (torch.zeros(1, 2, 4), "sum")]:
            with self.assertRaises(ValueError):
                r.channels(z, w, s)
