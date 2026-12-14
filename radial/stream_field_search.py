"""Certified highest-score lookup. Request a full softmax separately for probabilities."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from .stream_impressions import BASE, SIZE, Images

SOURCE = Path(__file__).resolve().parent / "cpu" / "stream_field.cpp"
FLAGS = (
    "-std=c++17",
    "-O3",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-shared",
    "-fPIC",
    "-Wall",
    "-Wextra",
    "-Werror",
)


@dataclass(frozen=True)
class Result:
    # Columns: lowest winning address, multiplicity, evaluated count, last frontier.
    selection: torch.Tensor
    # Maximum logit, then the strict upper bound on anything unseen.
    scores: torch.Tensor

    @property
    def indices(self):
        return self.selection[:, 0].long()

    def gather(self, bank: Images):
        return bank.tiles.index_select(0, self.indices)


@lru_cache(maxsize=1)
def native():
    """Build the bundled source into a fresh private directory once per process."""
    with TemporaryDirectory(prefix="es-field-") as name:
        target = Path(name) / "mode.so"
        subprocess.run(["g++", *FLAGS, str(SOURCE), "-o", str(target)], timeout=60, check=True)
        dll = ctypes.CDLL(str(target))
        digest = sha256(target.read_bytes()).hexdigest()
    f = dll.field_search
    f.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
    f.restype = ctypes.c_int
    return f, digest


def cpu(scores: torch.Tensor, assigned: torch.Tensor) -> Result:
    """Exact direct/coordinate competition on contiguous float32 scores."""
    if not (
        scores.ndim == 2
        and scores.device.type == "cpu"
        and scores.dtype == torch.float32
        and assigned.ndim == 1
        and assigned.device.type == "cpu"
        and assigned.dtype == torch.int32
        and scores.is_contiguous()
        and assigned.is_contiguous()
        and scores.shape[1] == 4 * BASE + assigned.numel()
        and assigned.numel() < SIZE
        and 1 <= scores.shape[0] <= 1 << 20
        and scores.layout == assigned.layout == torch.strided
        and not scores.is_neg()
        and not assigned.is_neg()
        and scores.data_ptr() % 4 == 0
        and assigned.data_ptr() % 4 == 0
    ):
        raise ValueError("Use a packed binary32 score matrix and matching int32 assignment")
    result = torch.empty((len(scores), 4), dtype=torch.int32, device="cpu")
    tops = torch.empty((len(scores), 2), dtype=torch.float32, device="cpu")
    status = native()[0](
        len(scores),
        len(assigned),
        assigned.data_ptr(),
        scores.data_ptr(),
        result.data_ptr(),
        tops.data_ptr(),
    )
    if status:
        raise ValueError(f"Cannot certify this score field (error {status})")
    return Result(result, tops)
