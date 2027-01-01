"""Null, interval and conditional support are distinct events."""

from collections import Counter, defaultdict
import math

import pytest
import torch

from equisymbol.evidence_pass.model import Support, objective, law, calibrated, shared
from equisymbol.phrase_reader import Field
from research.evidence_pass import sources
from research.open_reading import reader


def test_rank_rule_at_ties_and_multiple_groups():
    one = [1] * 2 + [3] * 23
    two = [2] * 2 + [4] * 11
    assert calibrated([one, two]) == 2
    assert calibrated([one]) == 3
    assert calibrated([two]) == 2
    assert sum(v > 2 for v in two) < 0.92 * 13
    for invalid in ([], [[]], [[math.nan]], [[math.inf]]):
        with pytest.raises(ValueError):
            calibrated(invalid)


def test_global_map_and_conditional_support_differ():
    cut = torch.tensor([[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]], dtype=torch.double)
    t = torch.full((2,), math.log(1.5), dtype=torch.double)
    null, proposed = law(t, cut.log())
    torch.testing.assert_close(null.exp() + proposed.exp().sum(-1), torch.ones_like(t))
    assert (proposed.max(-1).values > null).tolist() == [False, True]
    assert ((t + cut.log().max(-1).values) > 0).tolist() == [False, True]
    assert (t > 0).all()


def test_pair_supervision_retains_unpaired_items():
    t = torch.tensor([-0.4, 0.4, 1.0], requires_grad=True)
    loss, binary, order, hits = objective(t, torch.tensor([1, 0, 1]), 1)
    assert hits == 0 and torch.allclose(order, torch.log1p(torch.exp(t[1] - t[0])))
    assert torch.equal(loss, binary + 0.5 * order)
    loss.backward()
    assert t.grad[0] < t.grad[2] < 0 < t.grad[1]
    x, y, z, h = objective(torch.zeros(1), torch.ones(1), 0)
    assert x == y and z == 0 and h == 0


def test_proposals_are_invariant_to_learning():
    torch.manual_seed(4001)
    reader_model = reader.deep(30).eval().requires_grad_(False)
    q = torch.tensor([[0, 6, 2, 2, 5, 2, 1, 1], [0, 5, 2, 2, 4, 7, 8, 2]])
    field = Field(
        q,
        torch.tensor([[1, 1, 4, 4, 4, 4, 0], [1, 4, 5, 5, 6, 6, 6]]),
        torch.randn(2, 7, 384),
        torch.rand(2, 7, 18),
        torch.tensor([[2, 4], [1, 6]]),
    )
    base = reader_model(field)
    head = Support().eval()
    original, logit = head.propose(reader_model, field)
    assert torch.equal(base, original)
    before = reader.code(reader_model)
    scratch = shared(reader_model, field)
    assert not scratch[0].requires_grad
    assert sum(p.numel() for p in head.parameters()) == 786817
    adam = torch.optim.AdamW(head.parameters(), lr=3e-4)
    for _ in range(2):
        head.train()
        adam.zero_grad()
        loss, *_ = objective(head(reader_model, field), torch.tensor([1.0, 0.0]), 1)
        loss.backward()
        adam.step()
    after, new = head.eval().propose(reader_model, field)
    assert torch.equal(base, after) and not torch.allclose(logit, new)
    assert reader.code(reader_model) == before and all(
        p.grad is None for p in reader_model.parameters()
    )


def test_publisher_unanswerable_label_blocks_plausible_answer():
    counts = Counter()
    row = dict(
        is_impossible=True, question="When did it open?", answers=[dict(text="at nine")]
    )
    ctx = "This notice gives a later departure at nine."
    merged = sources.surface(row, ctx, "a", "books", "en", "train", counts)
    assert merged["gold"] == [] and not merged["yes"]
    row["is_impossible"] = False
    good = sources.surface(row, ctx, "b", "books", "en", "train", counts)
    assert good["gold"] == ["at nine"] and good["yes"]
    stats = defaultdict(Counter)
    book = list(sources.pair_course([merged, good], stats))
    assert [x["yes"] for x in book[0]["items"]] == [True, False]
    assert all(set(x) == {"uid", "yes", "q"} for x in book[0]["items"])
    assert not sources.surface(
        row, "It is closed.", "b", "books", "en", "train", counts
    )


def test_operating_decisions_and_article_intervals():
    from research.evidence_pass import actions, grade, check

    for label in ("en", "external", "retained_zh"):
        rows = []
        independent = []
        gold = {}
        c = dict(support=0.1, logMass=-1)
        for j in range(20):
            if label != "en" and j % 3 == 0 and not label.startswith("retained_"):
                continue
            pos = (j % 2 == 0) or label.startswith("retained_")
            uid = str(j)
            valid = j != 7
            exposure = dict(
                status="chosen" if valid else "unavailable",
                support=0.05 if j % 3 == 1 else 0.25,
                logMass=-0.6 if j % 4 == 2 else -1.5,
            )
            got = actions.actions(exposure, c)
            exact = pos and j % 5 != 0 and valid
            group = str(j if label == "external" else j // 4)
            gold[uid] = dict(
                yes=pos, lang="en", group=group, gold=["help"] if pos else []
            )
            row = dict(
                uid=uid,
                lang="en",
                support=exposure["support"],
                logMass=exposure["logMass"],
                pair=str(j // 2),
                p=str(j // 2),
                group=group,
                yes=pos,
                valid=valid,
                exact=exact,
                decision=got,
                latency_ms=12,
            )
            rows.append(row)
            independent.append(
                check.recount(dict(row, answer="help" if exact else "hi"), gold, c)
            )
        result = grade.report(rows, label)
        assert not gold and result["policies"]["none"]["answers"] == 0
        out = check.uncertainty(independent, label, result)
        assert out["intervals"] == {"en": 16, "external": 12, "retained_zh": 4}[label]
        assert out["maximum_error"] < 1e-12
