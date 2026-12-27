"""Check the differentiable lattice at logits with arbitrary terminal positions."""

import torch

from equisymbol.reading_length import law


def probability_derivatives(x, y, tensors, grad, fast):
    from equisymbol.reading_length.lattice import execute

    weights = [t.detach().requires_grad_() for t in tensors]
    last = (y > 0).sum(1) + 1
    s = law.log_edges(law.probabilities(x, y, *weights)).contiguous()
    fn = execute if fast else law.reference
    value = fn(s, last)
    jac = torch.autograd.grad(value, [s, *weights], grad_outputs=grad.to(value))
    return [value.detach(), *jac]


def compare(x, y, tensors):
    x, y = x.contiguous(), y.contiguous()
    grad = torch.linspace(-1, 1, len(x), device=x.device)
    precise = probability_derivatives(x, y, [w.double() for w in tensors], grad, False)
    actual = probability_derivatives(x, y, [w.float() for w in tensors], grad, True)
    errors = {}
    for name, a, b in zip(
        ("log", "edge", "draw", "pointer", "switch", "duration"),
        actual,
        precise,
        strict=True,
    ):
        error = float(((a.double() - b).abs() / (1 + b.abs())).max().cpu())
        assert error < 8.0e-4, (name, error, x.shape, y.shape)
        errors[name] = error
    return dict(
        batch=len(x),
        width=x.size(1),
        steps=y.size(1),
        maximum=errors,
        comparisons=sum(a.numel() for a in actual),
    )


def fixtures(device):
    torch.manual_seed(529)
    records = []
    for sites, steps, letters in [
        (5, 1, 4),
        (13, 9, 3),
        (47, 32, 12),
        (102, 41, 9),
        (512, 97, 97),
    ]:
        batch = 4
        x = torch.randint(1, letters, (batch, sites), device=device)
        y = torch.randint(1, letters, (batch, steps), device=device)
        x[:, 0] = x[:, -1] = x[:, sites // 2] = 0
        # The last row has long overlapping runs. Others reach EOS earlier.
        x[-1, 1 : sites // 2] = 1
        y[-1, :] = 1
        for i in range(batch):
            y[i, (i * (steps - 1)) // (batch - 1) :] = 0
        shape = (batch, steps)
        scores = [
            torch.randn(*shape, letters, device=device),
            torch.randn(*shape, sites, device=device).masked_fill(
                x[:, None, :] == 0, -torch.inf
            ),
            torch.randn(*shape, device=device) * 2,
            torch.randn(*shape, law.LIMIT, device=device),
        ]
        records.append(compare(x, y, scores))
    return records
