import pytest
import torch
from research.direct_questions.greedy import Argmax, PAD, EOS


def test_greedy_traces_stop_and_padding():
    audit = Argmax()
    x = torch.tensor([[EOS[1], PAD], [7, EOS[0]]])
    for z in (x[:, 0], torch.tensor([9, EOS[0]])):
        s = torch.zeros(2, 151646)
        s[torch.arange(2), z] = 2
        assert audit(x, s) is s
    assert audit.check(x) == 3
    for i, j in ((1, 0), (0, 0), (0, 1)):
        bad = x.clone()
        bad[i, j] = 1
        with pytest.raises(ValueError):
            audit.check(bad)
