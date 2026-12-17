"""A changed language body must still use the verified alphabet and heads."""

from types import SimpleNamespace
from hashlib import sha256

import torch
import pytest
from safetensors.torch import save_file

from equisymbol import context_words as w
from equisymbol.context_reader import ContextReader
from equisymbol.grouped_reading import Field


def test_allow_context_shift_only(tmp_path):
    torch.manual_seed(131)
    net = ContextReader().eval().requires_grad_(False)
    path = tmp_path / "camera-parent"
    save_file(net.state_dict(), path)
    pin = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        w.certificate(path, "0" * 64)
    proof = w.certificate(path, pin)
    meta = {"context": pin, "learning": "joint"}
    student = Field("deletion").eval().requires_grad_(False)
    del net.blocks[1]
    student.load_state_dict(net.state_dict())
    reader = SimpleNamespace(fit="fit", eye=torch.nn.Identity().eval(), layer=student)
    for k, p in student.named_parameters():
        if not k.startswith(w.FIXED):
            p.add_(0.01)
    w.check(reader, proof, meta)
    with pytest.raises(ValueError):
        w.check(reader, proof, dict(meta, context="other"))
    for name in w.FIXED:
        p = next(p for k, p in student.named_parameters() if k.startswith(name))
        old = p.clone()
        p.add_(0.01)
        with pytest.raises(ValueError):
            w.check(reader, proof, meta)
        p.copy_(old)
    w.check(reader, proof, meta)
    reader.layer.train()
    with pytest.raises(ValueError):
        w.check(reader, proof, meta)
