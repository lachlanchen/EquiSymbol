from pathlib import Path
from hashlib import sha256
import pytest
import torch
from safetensors.torch import save_file
from equisymbol import read_original as app
from research.return_original import service


def test_restore(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    model = app.match.matcher().eval()
    state = tmp_path / "new.safetensors"
    save_file(model.state_dict(), str(state))
    receipt = tmp_path / "fit.json"
    monkeypatch.setattr(app, "RECEIPT", receipt)
    old = app.match.load
    monkeypatch.setattr(app.match, "load", lambda **kw: old(path=state, **kw))
    doc = dict(
        stage="fit",
        steps=29,
        total_steps=29,
        weights=sha256(state.read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        discarded=False,
    )
    receipt.write_text(app.json.dumps(doc))
    pin = sha256(receipt.read_bytes()).hexdigest()
    restored, n, sha = app.restore("cpu", pin)
    assert n == doc["parameters"] and sha == doc["weights"] and not restored.training
    with pytest.raises(ValueError):
        app.restore("cpu", "bad")
    receipt.write_text(app.json.dumps(doc | {"steps": 28}))
    with pytest.raises(ValueError):
        app.restore("cpu", sha256(receipt.read_bytes()).hexdigest())


def test_args():
    assert service.LIST == Path("read-original-files.txt")
    opts = app.arguments(
        ["--page", "a.png", "--text", "Where?", "--evidence", "--out", "b"]
    )
    assert opts.evidence and opts.parts == [("--text", "Where?")]
    assert app.arguments(["--serve", "--device", "0"]).serve
