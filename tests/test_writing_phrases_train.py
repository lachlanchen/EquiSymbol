"""Check a common replay buffer with aliases that differ by face."""

import math
import numpy as np
import torch
from research.writing_phrases import train as z
from equisymbol.visual_dialogue import phrase_writer as p


def test_membership_across_fonts_and_hot_buffer():
    torch.manual_seed(7)
    widths = [5, 7]
    tables = [
        [[1, 2, 2, 2], [1, 2, 2, 2], [4, 1, 2, 1]],
        [[1, 2, 2, 2], [3, 1, 1, 2], [5, 6, 1, 2]],
    ]
    books = [
        p.Book(np.zeros((n, 4, 4), np.uint8), rows, 4, "cpu")
        for n, rows in zip(widths, tables)
    ]
    reader = p.Writer(
        3, p.Shape(width=16, heads=2, hidden=24, side=4, classes=4, blocks=1)
    )
    state = z.Buffer(books)
    pointers = [getattr(state.state, k).data_ptr() for k in state.fields]
    labels = torch.tensor([0, 1, 2], dtype=torch.long)
    x = torch.randint(0, 5, (3, 64), dtype=torch.int32)
    for f in (0, 1, 0):
        state.select(f)
        assert pointers == [getattr(state.state, k).data_ptr() for k in state.fields]
        a = p.observe(reader(x, books[f]), books[f], labels)
        b = p.observe(reader(x, state.state), state.state, labels)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
        b.sum().backward()
        assert all(
            v.grad is not None and v.grad.isfinite().all() for v in reader.parameters()
        )


def test_course_exposures():
    n = 12387
    x = z.shuffle(n)
    assert x.shape == (math.ceil(n / 384) * 12, 384)
    for block in np.split(x, 12):
        assert np.array_equal(np.sort(block[block >= 0]), np.arange(n))
        assert sum(block[-1] >= 0) == n % 384
    assert math.isclose(z.schedule(len(x), len(x)), 0.1)
    assert z.schedule(math.ceil(len(x) * 0.05), len(x)) == 1
    assert np.array_equal(x, z.shuffle(n))


def test_each_matrix_decay_and_both_rates():
    net = p.Writer(
        9, p.Shape(width=16, heads=2, hidden=24, side=4, classes=4, blocks=1)
    )
    seen = set()
    names = {id(q): name for name, q in net.named_parameters()}
    for group in z.parameter_groups(net, z.PEAKS):
        for parameter in group["params"]:
            name = names[id(parameter)]
            assert name not in seen
            assert group["weight_decay"] == (0.1 if parameter.ndim >= 2 else 0)
            assert group["lr"] == (0.00012 if name.startswith("reader.") else 0.001)
            seen.add(name)
    assert set(names.values()) == seen
