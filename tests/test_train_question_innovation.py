"""Actual optimizer and save/load boundaries on short unsigned examples."""

import json
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from research import train_stream_question_innovation as fit
from radial import stream_question_admission as reader
from radial.stream_image_pointer import Page


class Cases:
    def __init__(self):
        self.bank = torch.randn(20, 256)
        self.keys = torch.randint(1, 20, (4, 48), dtype=torch.int32)
        self.sizes = torch.tensor([[5, 18], [5, 18], [6, 23], [6, 23]])
        self.keys[torch.arange(48)[None] >= self.sizes.sum(1, keepdim=True)] = 0

    def get(self, n, ids):
        assert n == 48 and list(ids) == [0, 1, 2, 3]
        page = Page(self.keys, torch.zeros((4, 48, 18), dtype=torch.uint8), None, self.sizes)
        return page, torch.tensor([[7 * 96, 10 * 96]] * 2 + [[14 * 96 + 2, -1]] * 2)


@pytest.mark.parametrize("method", ["ridge", "scalar"])
def test_complete_path(tmp_path, method):
    torch.manual_seed(26)
    cases = Cases()
    old = fit.Selector("shift")
    model = fit.initialize(old, method)
    first = fit.earlier.signature(old)
    assert model.arm == "shift"
    opt = fit.setup(model, "cpu")
    orders = [("dr", 48, np.arange(4, 6), np.arange(2))] * 14830
    with pytest.raises(ValueError):
        fit.update("guess", model, opt, (orders, None, cases), 1, cuda=False)
    for i in (1, 2, 3):
        vals = fit.update(method, model, opt, (orders, None, cases), i, cuda=False)
        assert vals.isfinite().all() and fit.measured(vals, 1)["questions"] == 4
    assert not torch.equal(model.extension.write.weight, torch.zeros_like(model.extension.write.weight))
    assert model.extension.kv.weight.grad.abs().sum() > 0
    assert first == fit.earlier.signature(old)
    assert fit.earlier.signature(model.field) != fit.earlier.signature(old.field)
    path = tmp_path / "weights.safetensors"
    save_file(fit.earlier.weights(model), str(path))
    doc = tmp_path / reader.STUDY / (method + ".json")
    doc.parent.mkdir(parents=True)
    doc.write_text(
        json.dumps(
            dict(
                arm=method,
                total=14830,
                steps=14830,
                parameters=400866,
                served=400866,
                file=path.name,
                weights=fit.sha(path),
            )
        )
    )
    tested = reader.load(method, fit.sha(doc), root=tmp_path)
    page = cases.get(48, [0, 1, 2, 3])[0]
    assert torch.equal(tested.layer(page, cases.bank), model.eval()(page, cases.bank))
    if method == "ridge":
        control = reader.load(method, fit.sha(doc), root=tmp_path, approximation=True)
        assert control.layer.extension.method == "scalar"
        assert fit.earlier.signature(control.layer) == fit.earlier.signature(model)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        reader.load(method, fit.sha(doc), root=tmp_path)
