"""Read and write a single glyph activation, retaining the exact input as an image."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import cv2
import torch

from . import stream_ink_profile as base
from .stream_feature_carrier import FeatureCamera
from .stream_feature_bridge import Bridge
from .stream_shared_brush import FORMAT, SharedReader


def load(path, pin, *, fast=False):
    card = Path(path)
    payload = card.read_bytes()
    if not pin or sha256(payload).hexdigest() != pin:
        raise ValueError("Unexpected camera profile")
    spec = json.loads(payload)
    if spec["format"] == FORMAT:
        if spec.get("approved") is not True:
            raise ValueError("Profile has not passed its registered evaluation")
        bridge = Bridge(FeatureCamera(SharedReader.load(card, pin), pin))
    else:
        bridge = base.load(card, pin)
    if fast:
        from .stream_fast_field import FastField, compiled

        compiled()
        reader = bridge.camera.reader
        reader.grid = FastField(reader.grid)
    return bridge


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--camera", nargs=2, metavar=("READER", "SHA256"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--fast", action="store_true", help="Compile the local CPU transforms")
    parser.add_argument(
        "--inspect", action="store_true", help="Decode an existing .eqv activation with the same camera"
    )
    edit = parser.add_mutually_exclusive_group()
    edit.add_argument("--edit", help="Propose one alternative character")
    edit.add_argument(
        "--undo", action="store_true", help="Revert one intervention on an existing activation"
    )
    a = parser.parse_args(argv)
    is_packet = a.input.suffix.lower() == ".eqv"
    if not a.camera and (not is_packet or a.fast or a.inspect or a.edit or a.undo):
        parser.error("Without a reader only recovery of the drawing is available")
    if a.undo and not a.inspect:
        parser.error("--undo requires --inspect")
    if a.edit is not None and len(a.edit) != 1:
        parser.error("Specify a single character")
    if a.input.stat().st_size > base.LIMIT:
        parser.error("Input too large")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = load(*a.camera, fast=a.fast) if a.camera else None
    summary, files = base.read(
        a.input.read_bytes(), is_packet, reader, inspect=a.inspect, edit="" if a.undo else a.edit
    )
    data = (json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    a.out_dir.mkdir(exist_ok=False, parents=True)
    for k, x in {**files, "result.json": data}.items():
        with (a.out_dir / k).open("xb") as file:
            file.write(x)
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
