"""Verify the separation with padding, virtual spaces and different lengths."""

import torch
import pytest
from equisymbol.page_first import Field, Reader, split
from equisymbol.phrase_reader import Reader as Parent, D
from .learning import address, parts, companion, twins, distance, Student
from .verify import local, single


def example():
    torch.manual_seed(19)
    words = torch.tensor(
        [[0, 5, 2, 2, 4, 6, 7, 2, 1, 1], [0, 8, 9, 5, 2, 2, 4, 6, 7, 2], [0, 9, 2, 2, 5, 6, 7, 2, 1, 1]]
    )
    sizes = torch.tensor([[1, 3], [3, 3], [1, 3]])
    owners = torch.tensor([[1, 5, 5, 6, 0, 0], [1, 2, 3, 7, 7, 8], [1, 4, 5, 6, 0, 0]])
    flags = owners | (1 << 10)
    eyes = torch.randn(3, 6, 384)
    geometry = torch.randn(3, 6, 18)
    eyes[1, 3:6] = eyes[0, 1:4]
    geometry[1, 3:6, :8] = geometry[0, 1:4, :8]
    return Field(words, flags, eyes, geometry, sizes)


def model(joint=False):
    m = Reader(18, joint=joint)
    nn = torch.nn.init
    nn.normal_(m.book.centers, std=0.1)
    nn.normal_(m.fuse.weight, std=0.02)
    nn.normal_(m.sequence, std=0.1)
    return m.eval()


def test_prefix_does_not_shift_the_delimiter():
    f = example()
    assert split(f.words).flatten().tolist() == [3, 5, 3]
    assert (address(f.words).sum(1) == 3).all()
    assert ((f.marks[0, 1] & 1023) - 1) != split(f.words)[0, 0]
    a, b = local(single(f, 0), False), local(single(f, 1), False)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    assert a[0].flatten().tolist() == [0, 4, 6, 7, 2]
    assert (a[1] & 1023).flatten().tolist() == [2, 2, 3]


@torch.inference_mode()
def test_one_memory():
    f = example()
    m = model()
    full = m.states(f)
    a, b = single(f, 0), single(f, 1)
    page = m.retain(*local(a, False), question=False)
    for t, x in enumerate([a, b]):
        query = m.retain(*local(x, True), question=True)
        cache = m.read_memory(x, query, page)
        joint = m(x)
        torch.testing.assert_close(cache, joint, atol=2.0e-5, rtol=2.0e-5)
        torch.testing.assert_close(full.scores[t, : joint.size(1)], joint[0], atol=2.0e-5, rtol=2.0e-5)
    torch.testing.assert_close(full.store[0, 3:8], full.store[1, 5:10], atol=2.0e-5, rtol=2.0e-5)
    assert (full.joint[0, 3:8] - full.joint[1, 5:10]).abs().max() > 0.01
    with pytest.raises(ValueError):
        model(True).retain(*local(a, True), question=True)
    with pytest.raises(ValueError):
        m.train().retain(*local(a, True), question=True)


def test_independence_of_matches_and_their_late_use():
    f = example()
    m = model()
    other = f.layout.clone()
    other[:, :, 8:] += 100
    y = m.states(f._replace(layout=other))
    x = m.states(f)
    assert torch.equal(x.store, y.store)
    assert not torch.equal(x.joint, y.joint)
    with torch.no_grad():
        joint = model(True)
        assert not torch.equal(joint.states(f).store, joint.states(f._replace(layout=other)).store)


def test_projection_target():
    f = example()
    mask = address(f.words)
    other = companion(f.words, 1)
    x = torch.randn(3, 10, 7)
    common, diff = parts(x, mask, other)
    shared = twins(common, other)
    delta = twins(diff, other)
    torch.testing.assert_close(shared[mask[:2]], common[:2][mask[:2]])
    torch.testing.assert_close(delta[mask[:2]], -diff[mask[:2]])
    total = common.clone()
    total[:2] += diff
    assert total[~mask].count_nonzero() == 0
    torch.testing.assert_close(total[mask].norm(dim=-1), torch.ones(9))
    shifted = x + torch.randn(3, 1, 7)
    a, b = parts(shifted, mask, other)
    torch.testing.assert_close(common, a)
    torch.testing.assert_close(diff, b)
    u, v = parts(x, mask, companion(f.words, 0))
    assert not len(v)
    torch.testing.assert_close(total, u)


def test_gradients_and_disposal():
    f = example()
    m = Student(18, joint=False).inherit(model_parent())
    live = address(f.words)
    parts_twins = parts(torch.randn(3, 10, D), live, companion(f.words, 1))
    result = m.states(f)
    value = distance(m.predict, result, live, *parts_twins).mean()
    loss = -result.scores.log_softmax(-1)[0, 96] + value
    loss.backward()
    assert torch.isfinite(loss)
    for x in (m.predict[0], m.predict[1], m.layers[0].out, m.layers[4].out):
        assert x.weight.grad.norm() > 0
    z = model()
    z.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("predict.")})
    assert torch.equal(m.eval()(f), z(f))


def model_parent():
    parent = Parent(18)
    torch.nn.init.normal_(parent.book.centers)
    return parent


def test_complete_objectives():
    from equisymbol.evidence_reader import EvidenceReader
    from .learning import ARMS, Run

    f = example()
    teacher = EvidenceReader(18, 12).eval().requires_grad_(False)
    torch.nn.init.normal_(teacher.book.centers)
    teacher.sequence.requires_grad_(False)
    frozen = model_parent()
    pair = torch.tensor([[0], [96], [0]])
    for name in ARMS:
        net = Student(18, joint=name == "joint").inherit(frozen)
        run = Run.create(name, net, teacher)
        result = run.update((f, pair, 1), torch.ones(3), 1, 4)
        assert (
            torch.isfinite(result).all()
            and result[-2] > 0
            and (result[-1] > 0).item() == (name == "predict")
        )
        assert all(x.grad is None for x in teacher.parameters())
        assert all((head.weight.grad is not None) == (name == "predict") for head in net.predict)
        assert net.layers[0].out.weight.grad.norm() > 0 and net.layers[-1].out.weight.grad.norm() > 0


def test_release_dimensions_and_cost():
    from . import release, grade
    from .inputs import ARMS

    assert ARMS == release.ARMS
    assert grade.REPEATS == 10000
    assert all(release.depth(k) == 5 for k in ARMS)
    assert all(
        (release.c.ROOT / file).is_file()
        for file in ("learning.py", "inputs.py", "train.py", "verify.py")
    )
    a, b = model_parent().inventory(), model().inventory()
    assert a["floating"] - b["floating"] == 1774464
    assert a["assignments"] == b["assignments"]
