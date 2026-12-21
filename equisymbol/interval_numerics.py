"""Exact repetition of the floating reductions in a single GPU inference worker."""

from __future__ import annotations
from contextlib import contextmanager
import os
import torch


def prepare():
    # Configure before the first GEMM, including capture warmup.
    setting = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if setting not in {":4096:8", ":16:8"}:
        raise RuntimeError("Require a deterministic cuBLAS workspace in this worker")


@contextmanager
def scores():
    """Use the deterministic kernels only for scoring. Restore the original policy."""
    prior = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(prior)
