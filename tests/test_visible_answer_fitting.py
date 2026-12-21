from hashlib import sha256
import json
import torch
from safetensors.torch import save
from research.visible_answer import train as t


def test_identical_starting_state_and_no_scoring_key(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "EPOCHS", 2)
    g = torch.Generator().manual_seed(9)
    batches = [
        t.batch(
            [
                (torch.randn(n, t.ink.CHANNELS, generator=g), [(0, n), (1, n)])
                for n in range(start, start + 3)
            ]
        )
        for start in [3, 9]
    ]
    a, left = t.learn(batches, False)
    b, right = t.learn(batches, True)
    assert left["initial"] == right["initial"]
    assert left["updates"] == right["updates"] == 4
    assert left["loss"] != right["loss"]
    info = {}
    for model, name in zip((a, b), ("visual", "position"), strict=True):
        file = name + ".safetensors"
        blob = save(model.state_dict())
        (tmp_path / file).write_bytes(blob)
        info[file] = sha256(blob).hexdigest()
    (tmp_path / "fit.json").write_text(json.dumps(dict(files=info)))
    x, m, _ = batches[0]
    for model, flag in zip((a, b), (False, True), strict=True):
        restored = t.ink.Reader.load(tmp_path, position_only=flag)
        assert torch.equal(model(x, m), restored(x, m))
