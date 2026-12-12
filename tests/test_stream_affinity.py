from types import SimpleNamespace

import torch
import pytest
from radial.stream_codec import V
from radial.stream_mix_decode import Prompt
from radial.stream_affinity import joined


def test_compare_without_changing_embeddings():
    a = torch.eye(4)
    b = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
    rows = [
        SimpleNamespace(
            prompt=(1, V, V + 1, V + 2, V + 3, 3), positions=(1, 2, 3, 4), objects=(0, 1, 2, 3)
        ),
        SimpleNamespace(prompt=(1, V, 2), positions=(1,), objects=(1,)),
    ]
    p = joined(rows, "cpu", a, b)
    x = Prompt.from_bound(rows, "cpu", a)
    y = Prompt.from_bound(rows, "cpu", b)
    assert torch.equal(p.occurrences.features, x.occurrences.features)
    m = p.occurrences.cues()
    assert torch.equal(m, y.occurrences.cues()) and not torch.equal(m, x.occurrences.cues())
    assert not m[1].any()
    assert not p.occurrences.hide().cues().any()
    for j in range(1, 4):
        # Repaint the keys strictly AFTER the current prefix.
        d = b.clone()
        d[j:] = b[j:].roll(1, -1)
        other = joined(rows, "cpu", a, d).occurrences.cues()
        assert torch.equal(m[0, : 5 * j], other[0, : 5 * j])
    with pytest.raises(ValueError):
        joined(rows, "cpu", a, b[:3])
