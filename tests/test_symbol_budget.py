import torch
from radial.symbol_budget import ARMS, BudgetLM, Config


def test_same_trunk_and_matched_conditional():
    torch.set_num_threads(1)
    c = Config(width=64, rank=16, layers=1, heads=2, length=8)
    ink = torch.randint(256, (6400, 128))
    x = torch.arange(16).reshape(2, 8)
    target = torch.tensor([0, 63, 64, 6399, 922, 909, 0, 922]).expand(2, -1)
    previous = None
    for name in ARMS:
        torch.manual_seed(123)
        model = BudgetLM(name, ink, c)
        if previous is not None:
            for a, b in zip(model.trunk.parameters(), previous.parameters()):
                assert torch.equal(a, b)
        previous = model.trunk
        lp = model.log_probs(x)
        torch.testing.assert_close(lp.exp().sum(-1), torch.ones_like(x).float())
        loss = model(x, target)
        expected = -lp.gather(-1, target[..., None]).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_categorical_neutral():
    torch.set_num_threads(1)
    for name in ("tier", "native", "factor"):
        model = BudgetLM(name, None, Config(width=64, rank=16, layers=1, heads=2, length=8))
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        lp = model.log_probs(torch.zeros((1, 1), dtype=torch.long))
        torch.testing.assert_close(lp.exp(), torch.full_like(lp, 1/6400))
