from hashlib import sha256
import numpy as np
import pytest
from safetensors.numpy import save
import torch
from radial.ilm.language import Model
from radial.ilm.weights import unpack
from radial.stream_glance import Selector
from radial.paired_ink import Paper
from radial.stream_glance_cpu import packed


@pytest.mark.parametrize("edition", ["original", "together", "more"])
def test_backbone_recovery(tmp_path, edition):
    torch.set_num_threads(1)
    model = Selector("shift")
    seed = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    weights = unpack(seed, edition=edition)
    assert np.array_equal(packed(weights), Paper(edition).weights)
    assert np.array_equal(weights["field.special.weight"][2], seed["field.special.weight"][2])
    model.load_state_dict({k: torch.from_numpy(x) for k, x in weights.items()}, strict=True)
    raw = save(weights)
    f = tmp_path / "s"
    f.write_bytes(raw)
    net = Model.load(f, sha256(raw).hexdigest())
    for q, p in [
        ("Where?", "Jill saw a snake beside the hut."),
        ("我们看见了谁？", "他们见到了司马光。"),
    ]:
        result = net.read(q, p)
        assert result == Model(edition=edition).read(q, p)
    with pytest.raises(ValueError, match="checksum"):
        Model.load(f, "0" * 64)
