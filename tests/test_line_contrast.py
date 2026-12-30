"""Exercise the real contrast head and every short CTC event, including empty tapes."""

from collections import defaultdict
from itertools import product
import math
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from equisymbol import line_encoder as model


def transcript(path, previous=0):
    out = []
    for k in path:
        if k and previous != k:
            out.append(k)
        previous = k
    return tuple(out)


def test_all_paths_and_marginal_law():
    torch.set_num_threads(1)
    for classes, steps in ((2, 6), (3, 5), (4, 4), (97, 1)):
        h = model.basis(classes)
        close = dict(atol=2e-14, rtol=0)
        torch.testing.assert_close(
            h.T @ h, torch.eye(classes - 1, dtype=h.dtype), **close
        )
        generator = torch.Generator().manual_seed(classes * 67)
        x, w, b = (
            torch.randn(*dims, dtype=h.dtype, generator=generator)
            for dims in ((steps, model.DIM), (classes, model.DIM), (classes,))
        )
        w = w / 12
        direct = F.linear(x, w, b)
        indirect = F.linear(F.linear(x, h.T @ w, h.T @ b), h)
        torch.testing.assert_close(
            direct - direct.mean(1, keepdim=True), indirect, **close
        )
        probs = direct.softmax(1)
        torch.testing.assert_close(probs, indirect.softmax(1), **close)
        totals = defaultdict(float)
        for path in product(range(classes), repeat=steps):
            totals[transcript(path)] += math.prod(
                float(probs[i, p]) for i, p in enumerate(path)
            )
        assert abs(sum(totals.values()) - 1) < 1e-13
        for y, mass in totals.items():
            loss = F.ctc_loss(
                indirect.log_softmax(1).unsqueeze(1),
                torch.tensor(y, dtype=torch.long),
                [steps],
                [len(y)],
                reduction="sum",
            )
            assert abs(math.exp(-float(loss)) - mass) < 2e-14
        # A repeated nonblank run needs an intervening blank.
        n = steps // 2 + 2
        if n <= steps:
            assert (1,) * n not in totals
            assert math.isinf(
                float(
                    F.ctc_loss(
                        indirect.log_softmax(1).unsqueeze(1),
                        torch.ones(n, dtype=torch.long),
                        [steps],
                        [n],
                        reduction="sum",
                    )
                )
            )


def test_hamming_bound_with_incoming_edge():
    gain = 0
    for n in range(5):
        pairs = list(product(range(3), repeat=n))
        objects = {i: [transcript(p, i) for p in pairs] for i in range(3)}
        for j, x in enumerate(pairs):
            for k, y in enumerate(pairs):
                differences = sum(x_i != y_i for x_i, y_i in zip(x, y, strict=True))
                for a, b in product(range(3), repeat=2):
                    edits = Levenshtein.distance(objects[a][j], objects[b][k])
                    assert edits <= 2 * differences + (a != b)
                    gain += a == b == 0 and differences == 1 and edits == 2
    assert gain > 0
