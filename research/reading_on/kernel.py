"""Compare all first derivatives, including blocked continuations and repeated marks."""

import torch
from equisymbol.reading_on.filter import observed


def compare(device):
    from equisymbol.reading_on.lanes import _read, _reverse
    from equisymbol.reading_on.filter import likelihood

    torch.manual_seed(9127)
    results = []
    for width, steps, n in ((13, 5, 3), (32, 11, 4), (73, 20, 3), (297, 17, 2)):
        symbols = 20
        x = torch.randint(1, symbols, (n, width), device=device)
        x[:, 0] = x[:, width // 2] = x[:, -1] = 0
        x[0, 1:5] = 1
        y = torch.randint(1, symbols, (n, steps), device=device)
        y[0, :3] = 1
        y[:, -1] = 0
        jump = (
            torch.randn(n, steps, width, device=device)
            .masked_fill(x[:, None, :] == 0, -torch.inf)
            .softmax(-1)
            * 0.7
        )
        drawn = 0.25 * torch.rand(n, steps, device=device) / symbols + 0.001
        gate = torch.rand(n, steps, device=device) * 0.999
        up = torch.randn_like(drawn)
        oracle = [v.double().requires_grad_(True) for v in (jump, drawn, gate)]
        answer = observed(x, y, *oracle)
        grads = torch.autograd.grad(answer, oracle, grad_outputs=up.double())
        if device == "cuda":
            train = [v.requires_grad_(True) for v in (jump, drawn, gate)]
            predicted = likelihood(x, y, *train)
            delta = torch.autograd.grad(predicted, train, grad_outputs=up)
        else:
            post, gaps, totals = [torch.empty_like(v) for v in (jump, drawn, gate)]
            delta = [torch.empty_like(v) for v in (jump, drawn, gate)]
            block = max(32, 1 << (width - 1).bit_length())
            _read[(n,)](
                x, y, jump, drawn, gate, post, gaps, totals, steps, width, block
            )
            _reverse[(n,)](
                x,
                y,
                jump,
                drawn,
                gate,
                post,
                gaps,
                totals,
                up,
                *delta,
                steps,
                width,
                block,
            )
            predicted = totals.log()
        result = dict(
            width=width,
            steps=steps,
            batch=n,
            comparisons=sum(t.numel() for t in oracle) + answer.numel(),
        )
        for name, actual, ref in zip(
            ("log", "jump", "drawn", "gate"),
            (predicted, *delta),
            (answer, *grads),
            strict=True,
        ):
            err = float(
                (
                    (actual.double().detach() - ref.detach()).abs()
                    / (1 + ref.detach().abs())
                )
                .max()
                .cpu()
            )
            assert err < 5e-4, (name, err, width)
            result[name] = err
        results.append(result)
    return results
