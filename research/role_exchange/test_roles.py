"""Exercise article geometry, unmarked distractors, losses and absent labels."""

import numpy as np
import torch
from research.mark_transport import transport as move
from research.mark_transport.course import bounds_of
from research.question_change import paths as d
from . import course as c, learn as l


def test_distractors_preserve_alternatives():
    page = np.array([4, 2, 8, 9, 2, 12, 13, 14, 15, 16], np.uint16)
    answers = [[5 * d.SPAN + 2, 9 * d.SPAN], [2 * d.SPAN + 1, 8 * d.SPAN]]
    pair, decoy = c.select(answers, page, 94, np.random.default_rng(99))
    assert pair == ((5, 8), (2, 4))
    assert len(set(decoy)) == 2 and all(a in (0, 1, 4) for a, b in decoy)
    rows = list(c.versions(page, pair, decoy, 32, [5, 7]))
    assert len(rows) == 4
    for marks, changed, tape, trace, projection in rows:
        assert len(changed) == 10 - 2 * int(marks[0]) - int(marks[1])
        assert sorted(changed[tape == 0].tolist()) == [37, 39]
        assert np.array_equal(changed[tape != 0], tape[tape != 0])
        assert np.array_equal(changed[projection[[8, 9]]], [15, 16])
        q = 3
        sites = l.projection(torch.tensor(trace[None]).long(), torch.tensor([[q, len(page)]]), 16)
        assert sites[0, :q].tolist() == list(range(q))
        assert (
            sites[0, q : q + 10].tolist() == (projection + q).tolist() and sites[0, q + 10 :].sum() == 0
        )
        dest = move.endpoints(sites)[0]
        for i in range(10):
            for j in range(i, 10):
                legal = int(dest[(q + i) * d.SPAN + j - i])
                assert bounds_of(legal) == (int(projection[i]) + q, int(projection[j]) + 1 + q)


def test_exclusions():
    rng = np.random.default_rng(77)
    assert c.select([[0], [0]], np.arange(4), 2, rng) == "overlap"
    assert c.select([[0], [2 * d.SPAN]], np.arange(4), 3, rng) == "short"


def test_repeated_instructor_matches_each_pair():
    state = torch.arange(30).reshape(6, 5)
    expanded = l.expand(state)
    assert expanded.shape == (24, 5)
    assert all(torch.equal(row, state[2 * (k // 8) + k % 2]) for k, row in enumerate(expanded))


def test_coupled_is_per_question():
    nll = torch.tensor([4.0, 1.0, 2.0, 3.0, 1.0, 3.0, 4.0, 1.0], requires_grad=True)
    pair = torch.zeros(4)
    weights = torch.ones(8)
    blank = torch.zeros_like(weights)
    simple = l.cost(nll, pair, weights, blank, False)
    robust = l.cost(nll, pair, weights, blank, True)
    assert simple == nll.mean() and robust == 0.5 * simple + 0.5 * 3.5
    robust.backward()
    assert nll.grad.tolist() == [0.1875, 0.0625, 0.0625, 0.1875, 0.0625, 0.1875, 0.1875, 0.0625]
    assert l.cost(nll, pair + 4, weights, blank + 1, True) == robust + 3


def test_colliding_intervals():
    # Both first cells map to the same observed drawing.
    table = torch.tensor([[0, 0, 1]])
    logits = torch.full((1, 3 * d.SPAN), -torch.inf)
    logits[0, [0, 1, d.SPAN, 2 * d.SPAN]] = 0
    result = move.transfer(logits.softmax(-1), move.endpoints(table))
    assert result[0, 0] == 0.75 and result[0, d.SPAN] == 0.25
    student = torch.full_like(logits, -torch.inf)
    student[0, [0, d.SPAN]] = 2 * torch.log(torch.tensor([0.75, 0.25]))
    loss, _ = move.transport(student, logits, None, None, table, False)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1.0e-6, rtol=0)


def test_packs():
    dtype = [("q", "i4"), ("p", "i4"), ("count", "i4")]
    rows = np.array([(10, 14, 1), (8, 14, 2)] * 24, dtype=dtype)
    clean = rows.copy()
    clean["p"][-8:] = 900
    clean["count"][-1] = 4
    lengths = np.ones(len(rows), np.int32) * 10
    parent = lengths.copy()
    parent[-1] = 900
    course = c.order(rows, lengths, clean, parent, 0)
    assert sorted(i for batch in course for i in batch.ids) == list(range(48))
    for batch in course:
        for i in range(0, len(batch.ids), 8):
            group = batch.ids[i : i + 8]
            assert group == tuple(range(group[0], group[0] + 8)) and group[0] % 8 == 0
        if 47 in batch.ids:
            assert batch.labels == 4 and batch.width >= 910 and batch.tokens >= 900
