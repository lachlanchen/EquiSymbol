from copy import deepcopy
import numpy as np
import pytest
import torch
from radial.stream_image_pointer import Page
from radial.stream_interval_votes import Selector, Votes, W
from research import train_stream_votes as trial


class Pictures:
    def __init__(self):
        self.bank = torch.rand(15, 256)

    def get(self, n, ids):
        assert ids.tolist() in ([7, 8, 9], [6, 7, 10, 11])
        b = len(ids)
        return Page(
            torch.randint(1, 15, (b, n)),
            torch.randint(0, 256, (b, n, 18), dtype=torch.uint8),
            None,
            torch.tensor([[3, n - 3]] * b),
        ), torch.tensor([[4 * W, 5 * W + 1]] * b)


@pytest.mark.parametrize("arm", ["teach", "vote"])
def test_new_and_old_requests_replay_deterministically(arm, tmp_path):
    torch.manual_seed(66)
    english = Pictures()
    chinese = Pictures()
    orders = [("en", 9, [], np.array([7, 8, 9])), ("cmrc", 15, [], np.array([3, 5]))] * 16
    sources = orders, english, chinese
    net = Votes(Selector("shift").eval().requires_grad_(False))
    before = deepcopy(net)
    opt = trial.setup(net, "cpu")
    text = trial.update(arm, net, opt, sources, 1, False)
    assert not torch.equal(net.reader.ends[1].weight, before.reader.ends[1].weight)
    assert not torch.equal(net.vote.weight, before.vote.weight)
    folder = tmp_path / "fit"
    folder.mkdir()
    trial.earlier.save(folder, net, opt, dict(step=1, job=arm))
    pair = trial.update(arm, net, opt, sources, 2, False)
    control = trial.setup(before, "cpu")
    state = trial.earlier.resume(folder, before, control, arm)
    assert state["step"] == 1
    after = trial.update(arm, before, control, sources, 2, False)
    assert torch.equal(pair, after)
    assert trial.earlier.signature(net) == trial.earlier.signature(before)
    summary = trial.measured(text + pair, 2)
    assert summary["questions"] == 7 and summary["pairs"] == 2
    assert summary["combined_per_step"] == pytest.approx(
        sum(t[0].item() + t[8].item() / t[1].item() for t in (text, pair)) / 2
    )
