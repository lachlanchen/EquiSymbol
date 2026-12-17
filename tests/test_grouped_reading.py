import pytest
import torch
from research.grouped_reading import train, learning
from radial.stream_image_pointer import Page
from equisymbol.grouped_reading import Shift, Field, extra, FREED, ADDED, MODES
from equisymbol.context_reader import ContextReader
from radial.stream_attention_transfer import SIDE
from research.missing_evidence import mask


def data():
    # First and second copies have different question length but identical page ink.
    keys = torch.tensor(
        [[30, 1, 2, 3, 4, 2, 6, 0], [10, 11, 1, 2, 3, 4, 2, 6], [55, 2, 4, 5, 6, 7, 0, 0]]
    )
    size = torch.tensor([[1, 6], [2, 6], [1, 5]])
    layout = torch.randint(0, 256, (*keys.shape, SIDE), dtype=torch.uint8)
    marks = torch.tensor([[0, 1, 2, 2, 1, 0, 0, 0]], dtype=torch.uint8)
    page = Page(keys, layout, None, size)
    return page, marks


@pytest.mark.parametrize("arm", MODES)
@pytest.mark.parametrize("latent", (False, True))
def test_transfer(arm, latent):
    torch.manual_seed(1234)
    page, boards = data()
    bank = torch.randn(56, 384)
    bank[0].zero_()
    teacher = ContextReader().eval()
    start = mask.differences(teacher.encoder, bank, page, boards)
    run = learning.CourseModel(teacher, arm, latent)
    opt = run.optimizer()
    params = train.options(run, opt)
    count = ADDED if arm == "grouped" else 0
    assert params["active"] == 1598434 - FREED + count
    assert params["learning"] == params["active"] + 65536 * latent
    assert len(run.net.blocks) == 1
    assert sum(x.numel() for k, x in run.net.named_parameters() if extra(k)) == count
    assert all(
        torch.equal(v, teacher.state_dict()[k]) for k, v in run.net.state_dict().items() if not extra(k)
    )
    for step in range(1, 3):
        z = learning.update(
            run, opt, bank, (page, torch.tensor([[96], [193], [0]]), 1), boards, step, 10, arm
        )
        assert (learning.report(z, 1)["mean_predictor_gradient"] > 0) == latent
        assert torch.isfinite(z).all()
    for k, v in run.net.named_parameters():
        if extra(k):
            assert v.grad is not None and v.grad.abs().sum() > 0
    assert learning.stationary(run.net) == params["stationary"]
    assert torch.equal(mask.differences(run.net.plain(), bank, page, boards), start)
    if latent:
        assert torch.equal(mask.differences(run.target, bank, page, boards), start)
    plain = torch.randn(1, 4, 384)
    roles = torch.zeros(1, 4, dtype=torch.long)
    sites = torch.tensor([[0, 3]])
    original = teacher.measurement(plain, roles, sites)
    x = run.net.eval().requires_grad_(False)
    with torch.inference_mode():
        r = x(page, bank)
        storage = x.fuse()
        assert (storage > 0) == (arm == "grouped")
        assert torch.equal(original, x.measurement(plain, roles, sites))
        torch.testing.assert_close(r, x(page, bank), rtol=3e-5, atol=4e-5)
        assert not any(k.endswith("merged") for k in x.state_dict())
        assert x.size() == teacher.size() - FREED + count
        if storage:
            assert not torch.equal(original, x.encoder(plain, roles)[:, [0, 3]])
            assert all(m.merged is not None for m in x.modules() if isinstance(m, Shift))


def test_reject_fuse_during_learning():
    net = Field("grouped")
    with pytest.raises(ValueError):
        net.fuse()
