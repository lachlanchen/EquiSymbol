"""Warm-start training from the offline reading edition and serve a signed local export."""

from pathlib import Path
from hashlib import sha256
import numpy as np
from safetensors.numpy import load
from .. import stream_glance_cpu as cpu
from ..paired_ink import Paper
from ..continuous_page import Reader


def read_file(file, pin):
    if not pin or len(pin) != 64:
        raise ValueError("Supply the SHA-256 of the requested reader")
    with Path(file).open("rb") as f:
        raw = f.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024 or sha256(raw).hexdigest() != pin:
        raise ValueError("Reader checksum mismatch")
    raw = load(raw)
    if not all(x.dtype == np.float32 and np.isfinite(x).all() for x in raw.values()):
        raise ValueError("Nonfinite or unexpected reader parameters")
    return raw


def split(state):
    return (
        {k: v for k, v in state.items() if not k.startswith("predict.")},
        {k[8:]: v for k, v in state.items() if k.startswith("predict.")},
    )


def load_reader(file, pin):
    """No Torch or moving target is restored here."""
    weights, _ = split(read_file(file, pin))
    return Reader(cpu.Reader(weights))


def unpack(seed_weights, edition="together"):
    """Invert the checked offline layout using the production packing function itself.

    The eye sees glyphs and turn markers. The packer drops three 32-channel
    entries that cannot contribute to a quotation. Keep only those entries from
    the new initialization. In particular, a new MASK embedding must be trained.
    """
    keys = list(seed_weights)
    template = {}
    n = 0
    for key in keys:
        x = seed_weights[key]
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Use a float32 initialization")
        template[key] = np.arange(n + 1, n + x.size + 1, dtype=np.float32).reshape(x.shape)
        n += x.size
    if n != cpu.PARAMETERS or n >= 2**24:
        raise ValueError("Unexpected backbone")
    zero = cpu.packed({k: np.zeros_like(x) for k, x in template.items()})
    index = cpu.packed(template)
    used = index != zero
    received = Paper(edition).weights
    if index.shape != received.shape or not np.array_equal(received[~used], zero[~used]):
        raise ValueError("Unknown packing constants")
    keys_flat = index[used].astype(np.int64)
    if not np.array_equal(keys_flat, index[used]) or len(np.unique(keys_flat)) != len(keys_flat):
        raise ValueError("Packing must have one destination per live weight")
    missing = np.delete(template["field.special.weight"], 1, axis=0).ravel()
    if not np.array_equal(np.setdiff1d(np.arange(1, n + 1), keys_flat), missing):
        raise ValueError("Unexpected omitted fields")
    values = np.concatenate([x.ravel() for x in seed_weights.values()])
    values[keys_flat - 1] = received[used]
    encoded = {k: values[x.astype(np.int64) - 1] for k, x in template.items()}
    if cpu.packed(encoded).tobytes() != received.tobytes():
        raise ArithmeticError("Offline reader did not round trip")
    return encoded
