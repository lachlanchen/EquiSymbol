"""Correct the writing representation without altering attention or its cache.

The two arms use the identical affine map at runtime. The history and the
visible action interpreter belong to the existing reader. No targets, stored
photographs or second pass are used here.
"""

from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256

import torch
from safetensors.torch import load

WIDTH = 4096
RANK = 14
FITS = ("odds", "state")
SIZE = WIDTH * (2 * RANK + 1)


class Transport(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        if set(tensors) != {"left", "right", "bias"}:
            raise ValueError("Expected an affine correction")
        left = tensors["left"]
        if left.ndim != 2:
            raise ValueError("Two factors required")
        d, r = left.shape
        if (
            not 1 <= r <= d
            or tensors["right"].shape != (r, d)
            or tensors["bias"].shape != (d,)
            or any(
                t.dtype != torch.float32
                or not torch.isfinite(t).all()
                or t.device != left.device
                for t in tensors.values()
            )
        ):
            raise ValueError("Invalid correction weights")
        for name, t in tensors.items():
            self.register_buffer(name, t.detach().contiguous().clone())
        self.busy = False
        self.eval()

    @classmethod
    def read(cls, path, expected, device):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Different reader update")
        obj = cls(load(raw))
        if obj.left.shape != (WIDTH, RANK):
            raise ValueError("Wrong backbone")
        return obj.to(device)

    def corrected(self, hidden):
        x = hidden.float()
        if (
            x.shape[-1] != self.left.shape[0]
            or self.training
            or self.left.dtype != torch.float32
        ):
            raise ValueError("Frozen correction and matching representation required")
        return x + ((x @ self.left) @ self.right + self.bias)

    def forward(self, hidden):
        return self.corrected(hidden).to(hidden.dtype)

    @contextmanager
    def enable(self, net):
        # Apply only at the actual classification call, not over a long prefix.
        # As with the other adapters, the caller owns the model lock.
        layer = net.lm_head
        if (
            self.busy
            or net.training
            or layer.training
            or layer.weight.requires_grad
            or layer.weight.device != self.left.device
            or layer.weight.shape[1] != self.left.shape[0]
            or layer._forward_pre_hooks
        ):
            raise RuntimeError("An idle inference head is required")

        def revise(mod, values):
            (x,) = values
            return (self(x),)

        handle = layer.register_forward_pre_hook(revise)
        self.busy = True
        try:
            yield
        finally:
            handle.remove()
            self.busy = False
