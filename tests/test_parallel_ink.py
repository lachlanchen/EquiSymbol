"""Same model and visible positions, including long repeated windows."""

from types import SimpleNamespace
import torch

from equisymbol.ink_span.context import Reader
from equisymbol.parallel_ink import enqueue, finish


@torch.inference_mode()
def test_windows():
    torch.manual_seed(42)
    model = Reader(5, depth=1).eval()
    for n, m in ((1, 1), (30, 7), (900, 128)):
        passage = torch.randn(n, 768)
        question = torch.randn(m, 768)
        assert finish(enqueue(model, passage, question)) == model.passage(
            passage, question
        )
    assert finish([]) is None


@torch.inference_mode()
def test_padded_scratch():
    torch.manual_seed(44)
    model = Reader(5, depth=1).eval()
    p, q = torch.randn(1027, 768), torch.randn(66, 768)
    x = torch.zeros((1, 512, 768))
    role = torch.zeros((1, 512), dtype=torch.long)
    live = torch.zeros((1, 512), dtype=torch.bool)
    out = torch.zeros((1, 512, 2))

    def replay():
        out.copy_(model.reader(x, role, live)[1])

    plan = SimpleNamespace(
        buckets=[(512, x, role, live, SimpleNamespace(replay=replay), out)]
    )
    base = enqueue(model, p, q)
    fast = enqueue(model, p, q, plan)
    assert len(base) > 2
    out.fill_(float("nan"))
    for (a, v), (b, w) in zip(base, fast, strict=True):
        assert a == b
        torch.testing.assert_close(v, w, rtol=1e-5, atol=1e-5)
