"""Compile an immutable one-view visual alphabet for the relation encoder."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os

import torch
from safetensors.torch import save, load

from radial.ilm.compact_lookup import _signature
from radial.ilm.language import Tape
from radial.ilm.miniature import DIM
from .relations import alphabet, encoder, DEFAULT, VisualIndex
from .optics import press


def _bytes(digest):
    return torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8)


def _state(reference, index):
    if index.references != (reference,):
        raise ValueError("Compile a single view")
    return save(
        dict(
            picture=_bytes(reference.fingerprint),
            encoder=_bytes(DEFAULT[1]),
            slots=torch.tensor(index.slots, dtype=torch.int64),
            vectors=index._vectors[0].cpu().contiguous(),
        )
    )


def _decode(payload, reference):
    tensors = load(payload)
    if set(tensors) != {"picture", "encoder", "slots", "vectors"}:
        raise ValueError("Unexpected optical index")
    for name, pin in (("picture", reference.fingerprint), ("encoder", DEFAULT[1])):
        if tensors[name].dtype != torch.uint8 or not torch.equal(tensors[name], _bytes(pin)):
            raise ValueError("Wrong alphabet or encoder")
    slots, v = tensors["slots"], tensors["vectors"]
    if (
        slots.dtype != torch.int64
        or slots.ndim != 1
        or not 1 <= len(slots) <= len(reference)
        or slots[0] < 0
        or slots[-1] >= len(reference)
        or not (slots[1:] > slots[:-1]).all()
    ):
        raise ValueError("Invalid optical addresses")
    if (
        v.dtype != torch.float32
        or v.shape != (len(slots), DIM)
        or not ((v.norm(dim=1) - 1).abs() < 1e-4).all()
    ):
        raise ValueError("Expected finite unit descriptors")
    return tuple(slots.tolist()), v


def compile_index(path, reference=None):
    """Create once on CPU. Return the byte digest for the caller to keep separately."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    reference = press() if reference is None else reference
    raw = _state(reference, alphabet(reference))
    _decode(raw, reference)
    digest = sha256(raw).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        out = Path(temp) / "index"
        out.write_bytes(raw)
        os.link(out, path)
    return digest


class Registry(VisualIndex):
    """Use the ordinary scorer with checked reference descriptors, preserving every tie."""

    def __init__(self, path, pin, *, reference=None, device="cpu"):
        if not isinstance(pin, str) or len(pin) != 64:
            raise ValueError("Supply an independent digest of the compiled index")
        with Path(path).open("rb") as f:
            payload = f.read((80 << 20) + 1)
        if len(payload) > 80 << 20 or sha256(payload).hexdigest() != pin:
            raise ValueError("Unverified optical index")
        ref = press() if reference is None else reference
        if not isinstance(ref, Tape):
            raise TypeError("Use a reference tape")
        self.slots, vectors = _decode(payload, ref)
        self.pin = pin
        self.references = (ref,)
        self.encoder = encoder(device=device)
        self._state = _signature(self.encoder)
        with torch.inference_mode():
            self._vectors = vectors.unsqueeze(0).to(device, copy=True)
            self._ok = torch.ones((1, len(self.slots)), device=device, dtype=torch.bool)
        self._check()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "file", type=Path, help="Create a new binary32 index for the standard print alphabet"
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(compile_index(args.file))


if __name__ == "__main__":
    main()
