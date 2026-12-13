"""CPU handwriting inference with a deferred Walsh projection.

Own the frozen model. Its last parameter is the normalized prototype matrix
in binary64. Loading through DeferredReader does not allocate the expanded
Walsh basis at any point. The higher precision can change last-place ties.
"""

from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from .stream_factor_code import Factors
from .stream_brush import SCALE, Reader, walsh


class Deferred:
    def __init__(self, model):
        if model.training or model.names.device.type != "cpu" or model.names.requires_grad:
            raise ValueError("Use a frozen CPU classifier")
        self.count = len(model.names)
        self.carrier = Factors(self.count)
        # Stream the conversion. Avoid keeping an unnormalized fp64 copy.
        with torch.no_grad():
            table = torch.empty_like(
                model.names, dtype=torch.float64, memory_format=torch.contiguous_format
            )
            for block, other in zip(table.split(1024), model.names.split(1024), strict=True):
                F.normalize(other.double(), dim=1, out=block)
            if not table.isfinite().all():
                raise ValueError("Invalid character keys")
            model.names = torch.nn.Parameter(table, requires_grad=False)
        self.table = model.names

    def scores(self, z, edit=None):
        if z.ndim != 2 or z.shape[1] != self.table.shape[1] or not len(z):
            raise ValueError("Embedding shape")
        value = F.normalize(z.detach().cpu().double(), dim=1)
        linear = SCALE * F.linear(value, self.table)
        field = walsh(F.pad(linear, (0, self.carrier.extent - self.count)))
        if edit is not None:
            field = edit(field)
        if (
            not isinstance(field, torch.Tensor)
            or field.shape != (len(z), self.carrier.extent)
            or field.dtype != torch.float64
            or field.device.type != "cpu"
            or not field.isfinite().all()
        ):
            raise ValueError("Invalid field")
        scores = walsh(field)[:, : self.count].contiguous()
        if not scores.isfinite().all():
            raise ValueError("Invalid score")
        return scores, field

    def code(self, address):
        if not isinstance(address, int) or isinstance(address, bool) or not 0 <= address < self.count:
            raise ValueError("Unknown character")
        v = self.table.new_zeros(self.carrier.extent)
        v[address] = 1.0
        return walsh(v)


class DeferredReader(Reader):
    """CPU only. The instance owns its normalized prototypes."""

    def __init__(self, model, letters, threshold):
        if (
            model.training
            or len(letters) != len(model.names)
            or len(set(letters)) != len(letters)
            or any(not isinstance(c, str) or len(c) != 1 for c in letters)
        ):
            raise ValueError("Invalid labels")
        if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("Invalid threshold")
        self.letters = tuple(letters)
        self.threshold = threshold
        self.model = model
        self.grid = Deferred(model)
