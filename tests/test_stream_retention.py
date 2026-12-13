import torch
from research.train_stream_retention import guidance, midpoint


def test_full_distribution():
    t = torch.tensor(
        [[[1.0, 2.0], [-torch.inf, -1]], [[2.0, -torch.inf], [-torch.inf, -torch.inf]]],
        requires_grad=True,
    )
    s = torch.tensor(
        [[[2.0, 5.0], [-torch.inf, 1]], [[4.0, -torch.inf], [-torch.inf, -torch.inf]]],
        requires_grad=True,
    )
    u = guidance(s, t)
    p, q = (s.flatten(1) / 2).softmax(1), (t.flatten(1) / 2).softmax(1)
    valid = q > 0
    assert torch.allclose(u.sum(), 4 * (q[valid] * (q[valid] / p[valid]).log()).sum())
    u.sum().backward()
    torch.testing.assert_close(s.grad.flatten(1), 2 * (p - q))
    assert torch.isfinite(s.grad).all() and t.grad is None
    assert torch.equal(guidance(s, s), torch.zeros(2))


def test_unmoved_parent_and_midpoint():
    a, b = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    x = torch.randn(8, 4)
    old = a(x)
    c = midpoint(a, b)
    torch.testing.assert_close(c(x), (old + b(x)) / 2)
    assert torch.equal(old, a(x))


def test_retention_and_guarded_precedence():
    from research.grade_stream_retention import decide
    from collections import defaultdict

    def sample():
        return dict(
            n=128, hits={k: dict(title=121, span=112, returned=11) for k in ("paired", "retained")}
        )

    earlier = defaultdict(sample)
    controls = dict(spell=dict(family=[0.03, 0.1], form=[0.01, 0.12]), paired=dict(mean=0.001))
    totals = dict(primary=dict(contrasts=dict(main=dict(retained_minus=controls))))
    assert decide(totals, earlier)["option"]
    earlier["last"]["hits"]["retained"]["title"] -= 3
    assert decide(totals, earlier)["option"]
    earlier["last"]["hits"]["retained"]["title"] -= 1
    earlier["replaced_zh"]["hits"]["retained"]["span"] -= 4
    earlier["absent"]["hits"]["retained"]["returned"] += 3
    controls["spell"]["form"][0] = 0.0
    controls["paired"]["mean"] = 0.0
    d = decide(totals, earlier)
    assert d["default"] == "spell" and not d["option"]
    assert {k for k, v in d["checks"].items() if not v} == {
        "last",
        "replaced_zh",
        "absent_pages",
        "complete_spell",
        "higher_than_paired",
    }


def test_two_units_of_uncertainty():
    from research.grade_stream_retention import measure, ARMS

    a = []
    for family in range(256):
        for form in [family % 16, 16 + (family + family // 16) % 16]:
            a.append(
                dict(
                    form=form,
                    family=family,
                    rows={k: dict(main=k == "retained" and form < 16) for k in ARMS},
                )
            )
    d = measure(a, "main")["retained_minus"]["spell"]
    assert d["gain"] == 256 and d["mean"] == 0.5 and d["family"] == [0.5, 0.5]
    assert 0 < d["form"][0] < 0.5 < d["form"][1] < 1
