"""Recover the original compact writer from a trusted offline edition.

Read HTML as data. No JavaScript, browser, external compiler or training
directory is needed. Use separate known digests of the file and checkpoint.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import save_file
import torch

from radial.ilm import checkpoint, small_pen

from . import revise


def _unpack(markers, packed, count):
    """Invert a permutation of exactly represented binary32 ordinals."""
    if not 0 < count < 1 << 24 or len(markers) != len(packed) or len(packed) != 4 * count:
        raise ValueError("Unexpected writer byte count")
    indexes = np.frombuffer(markers, "<f4")
    data = np.frombuffer(packed, "<f4")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite writer parameter")
    if not np.all((indexes >= 0) & (indexes < count)):
        raise ValueError("Out-of-range parameter ordinals")
    order = indexes.astype(np.int32)
    if not np.array_equal(order, indexes) or not np.all(np.bincount(order, minlength=count) == 1):
        raise ValueError("Packing must use each writer parameter once")
    restored = np.empty(count, np.float32)
    restored[order] = data
    return torch.from_numpy(restored)


@torch.no_grad()
def _restore(items):
    for key, value in revise.web.inventory().items():
        if items[key] != value:
            raise ValueError("The browser uses different visual assets", key)
    bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
    with torch.random.fork_rng(devices=[]):
        net = small_pen.new_writer(bank).cpu().eval()
        eye = checkpoint.redraw.native.visual.camera(device="cpu").eval()
    pos = 0
    for param in net.parameters():
        stop = pos + param.numel()
        param.copy_(torch.arange(pos, stop, dtype=torch.float32, device="cpu").view_as(param))
        pos = stop
    header, marked = revise.web.product(eye, net)
    raw = items["weights"]
    a, b = revise.START, revise.END
    if (
        pos != revise.PEN
        or len(marked) != revise.SIZE
        or revise._signature(header.encode()) != revise.LAYOUT
    ):
        raise ValueError("Incompatible layout for model recovery")
    if marked[:a] != raw[:a] or marked[b:] != raw[b:]:
        raise ValueError("The camera, rotations or group sizes differ")
    ordered = _unpack(marked[a:b], raw[a:b], pos)
    pos = 0
    for param in net.parameters():
        stop = pos + param.numel()
        param.copy_(ordered[pos:stop].view_as(param))
        pos = stop
    if revise.web.product(eye, net)[1] != raw:
        raise ValueError("Repacking changed the recovered browser model")
    return net


def recover(document, document_sha256, writer_sha256, output):
    """Create a new checkpoint only when both external identities agree."""
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    _, items = revise._read(document, document_sha256)
    model = _restore(items)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp, "writer.safetensors")
        save_file(model.state_dict(), str(path))
        n = path.stat().st_size
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != writer_sha256:
            raise ValueError("Recovered writer does not match the expected checkpoint SHA-256")
        os.link(path, dest)
    return dict(
        format="writer-recovery/1",
        document=document_sha256,
        writer_sha256=digest,
        parameters=revise.PEN,
        layout=revise.LAYOUT,
        file_bytes=n,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, help="Offline writer HTML")
    parser.add_argument("--document-sha256", required=True)
    parser.add_argument("--writer-sha256", required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New .safetensors file in an existing directory"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        receipt = recover(args.document, args.document_sha256, args.writer_sha256, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
