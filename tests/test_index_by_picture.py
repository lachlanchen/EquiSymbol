"""Physical address coding, interpolation, enumeration and matching."""

import itertools

import pytest
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import page_search as p
from research.page_search import fit


def codes(n):
    g = torch.Generator().manual_seed(117 + n)
    return torch.softmax(torch.randn(n, 16, 16, generator=g), dim=-1)


def test_lexical_address_and_eight_bytes():
    z = torch.arange(4096).view(-1, 16) % 16
    b = p.pack(z)
    assert b.shape == (256, 8) and b.nbytes == 8 * len(z)
    assert b[0].tolist() == [16 + 34 * i for i in range(8)]
    assert torch.equal(p.unpack(b), z)
    for bad in [z - 1, z + 1, z.float(), z[:0]]:
        with pytest.raises(ValueError):
            p.pack(bad)
    with pytest.raises(ValueError):
        p.unpack(torch.zeros(2, 8))


def test_patch_address_and_invariance():
    m, n = codes(6), codes(10)
    z = n.argmax(-1)
    g = torch.Generator().manual_seed(7714)
    perm = torch.stack([torch.randperm(16, generator=g) for _ in range(16)])
    raw = p.lookup(m, p.pack(z))
    alt = p.lookup(
        m.gather(2, perm.expand_as(m)),
        p.pack(n.gather(2, perm.expand_as(n)).argmax(-1)),
    )
    assert torch.equal(raw, alt)
    true = torch.stack(
        [
            (
                (
                    m[torch.arange(6)[:, None], torch.arange(16)[None, :], j]
                    .double()
                    .mean(1)
                )
                * 2**24
            ).round()
            for j in z
        ],
        1,
    )
    assert (raw - true).abs().max() <= 1
    assert (raw - p.full(m, fit.unit(n))).abs().max() <= 1


def test_rank_complete_product_ties_and_certificate():
    q = codes(4)
    pages = [codes(k) for k in (4, 5, 6, 3)]
    dense = p.solve(q, pages, packed=False, block=10)
    hard = p.solve(q, [p.pack(x.argmax(-1)) for x in pages], block=10)
    proof = p.check_path(q, pages, dense, hard, block=10)
    assert proof["page"] == dense.winner
    for k, v in enumerate(pages):
        matrix = p.lookup(q, p.pack(v.argmax(-1)))
        assert hard.scores[k] == max(
            sum(int(matrix[i, j]) for i, j in enumerate(path))
            for path in itertools.product(range(len(v)), repeat=4)
        )
    page = p.pack(torch.zeros(7, 16, dtype=torch.long))
    r = p.solve(q, [page] * 3)
    assert r.order == [0, 1, 2] and r.path == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        p.solve(q, [page], block=5)


def test_two_witness_certificate():
    tested = 0
    for a, b, c, e in itertools.product(range(1, 9), repeat=4):
        r = p.certificate([a + 10, 10], [b + 10, 10], 10 - c, 10 - e)
        # Inspect the intersection and both endpoints independently.
        num = a + e
        den = a + b + c + e
        assert r["passed"] == (
            max(a * (den - num) - c * num, b * num - e * (den - num)) > 0
        )
        tested += 1
    assert tested == 4096
    assert not p.certificate([4, 3], [4, 3], 0, 0)["passed"]
    assert not p.certificate([4, 4], [4, 3], 4, 4)["passed"]
    assert p.certificate([2**40, 3], [2**40, 3], 4, 4)["passed"]
    with pytest.raises(ValueError):
        p.certificate([1, 2], [1, 2], 3, 1)


def test_gradient_and_learning_boundaries():
    model = p.Alphabet(torch.zeros(p.DIM), torch.ones(p.DIM))
    gen = torch.Generator().manual_seed(1317)
    group = (
        torch.randn(31, p.DIM, generator=gen).bfloat16(),
        [2, 5, 6],
        [2, 3, 2, 5, 4, 2],
    )
    report = fit.check(model, group, 128)
    assert report["lookup_error"] < 1.0e-6
    assert report["max_gradient_error"] < 1.0e-8
    assert fit.update(model, fit.optimizer(model), group, 0, 128) == report["update"]
    assert fit.learn.digest(model.state_dict()) == report["first"]
    restored = p.Alphabet.restore(save(model.state_dict()), "cpu")
    assert torch.equal(model.encode(group[0]), restored.encode(group[0]))
    with pytest.raises(ValueError):
        fit.objective(model(group[0]), [4], [27])


def test_balanced_libraries():
    records = [
        dict(library=k)
        for k, n in zip(("en", "zh", "book"), (17, 19, 32))
        for _ in range(n)
    ]
    flow = list(fit.batches(records))
    assert len(flow) == 30
    assert all(
        len(set(records[i]["library"] for i in b)) == 1 and 1 < len(b) <= 17
        for b in flow
    )
    assert flow == list(fit.batches(records))
    assert sorted(j for b in flow for j in b) == sorted(list(range(68)) * 6)


def test_direction_and_both_answers():
    from research.page_search import grade, rank, study

    def profile(i, k):
        z = [-1] * k
        z[i] = 5
        return dict(scores=z, winner=i, path=[0, 0, 0])

    input_ = []
    for n in (128, 128, 64):
        total = len(input_)
        for i in range(n):
            views = []
            for _ in range(2):
                views.append(
                    dict(
                        packed=profile(i, n),
                        initial=profile(0, n),
                        dense=profile(i, n),
                        direct=profile(0, n),
                        certificate=dict(passed=True),
                    )
                )
            input_.append((total + i, views))
    subsets = [rank.submit(input_[a:b]) for a, b in [(0, 128), (128, 256), (256, 320)]]
    data = []
    for k, group in zip(study.FAMILIES, subsets):
        for r in group:
            row = dict(
                pair=r["pair"],
                slot=r["slot"],
                library=k,
                photos_equal=False,
                rank={m: grade.rank(r[m], r["index"]) for m in study.READERS},
                certificate=True,
                same_page=True,
                correct=True,
                written=bool(r["slot"]),
                joint=bool(r["slot"]),
                after=dict(stop="eos"),
            )
            data.append(row)
    out = grade.survey(data)
    assert out["retrieval_pass"] and not out["joint_pass"]
    measures = out["libraries"]["pooled"]["measures"]
    assert measures["packed"]["pairs"] == 320
    assert measures["written"]["hit"] == 320 and measures["joint"]["pairs"] == 0
    assert measures["other"]["pairs"] == 0 and measures["initial"]["pairs"] == 3
    assert out["paired"]["packed-dense"]["lower"] == 0
