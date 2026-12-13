"""Inspect one glyph. The raw view is usable with no classifier or installed font."""

from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

from .stream_folio import png
from .stream_feature_bridge import Bridge
from .stream_feature_carrier import Plane, FeatureCamera, MAX_PIXELS

LIMIT = MAX_PIXELS * 8


def load(path, pin):
    card = Path(path)
    raw = card.read_bytes()
    if not pin or sha256(raw).hexdigest() != pin:
        raise ValueError("Unknown glyph camera")
    from .stream_packed_brush import FORMAT as PACKED, PackedReader
    from .stream_brush import FORMAT as ORDINARY
    from .stream_brush_field import DeferredReader

    manifest = json.loads(raw)
    family = manifest["format"]
    if family not in (PACKED, ORDINARY):
        raise ValueError("Unknown glyph encoding")
    if manifest.get("approved", True) is not True:
        raise ValueError("Unreleased glyph camera")
    cls = PackedReader if family == PACKED else DeferredReader
    return Bridge(FeatureCamera(cls.load(card, pin), pin))


def source(raw, packet=False):
    """If reobserving a visual packet, discard any claimed label or intervention."""
    if not raw or len(raw) > LIMIT:
        raise ValueError("Expected at most 8 MiB")
    if packet:
        return Plane.from_bytes(raw).glyph.original()
    with Image.open(BytesIO(raw)) as image:
        if getattr(image, "n_frames", 1) != 1 or image.width * image.height > MAX_PIXELS:
            raise ValueError("Use one image with at most 1,048,576 pixels")
        return image.convert("RGBA")


def read(raw, packet, bridge, *, inspect=False, edit=None):
    image = source(raw, packet)
    wire = None
    details = None
    pixels = image.tobytes()
    if inspect and not packet:
        raise ValueError("Only a visual packet has stored features")
    if bridge is not None:
        if not inspect:
            # Both a photograph and a foreign packet enter through the physical channel.
            data = bridge.camera.planes([image])[0]
            wire = Plane.from_field(data.field).to_bytes()
        else:
            wire = raw
        restored, result = bridge.inspect(wire, change=edit is not None, value=edit or None)
        wire = restored.to_bytes()
        details = result.reading.summary()
        image = restored.glyph.original()
    elif not packet or inspect or edit is not None:
        raise ValueError("Supply a matching camera for interpretation")
    elif packet:
        wire = raw
    if image.tobytes() != pixels:
        raise ArithmeticError("Reading changed the input drawing")
    projection = Plane.from_bytes(wire)
    metadata = dict(
        source="stored" if inspect else "recaptured" if bridge else "image_only",
        input_type="activation" if packet else "image",
        model=projection.model.hex(),
        edited=projection.changed is not None,
        width=image.width,
        height=image.height,
        rgba=sha256(pixels).hexdigest(),
        input_sha256=sha256(raw).hexdigest(),
        reading=details,
    )
    result = {"image.png": png(image), "layer.eqv": wire}
    metadata["files"] = {k: sha256(v).hexdigest() for k, v in result.items()}
    return metadata, result


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("input", type=Path, help="One image or .eqv activation")
    args.add_argument("--out-dir", type=Path, required=True)
    args.add_argument("--camera", nargs=2, metavar=("READER", "SHA256"), help="Verified local reader")
    args.add_argument(
        "--inspect",
        action="store_true",
        help="Project stored features instead of recapturing the drawing",
    )
    intervention = args.add_mutually_exclusive_group()
    intervention.add_argument("--edit", help="Try an alternative class, retaining the image")
    intervention.add_argument("--undo", action="store_true", help="Remove a stored intervention")
    opts = args.parse_args(argv)
    if opts.input.stat().st_size > LIMIT:
        args.error("File exceeds 8 MiB")
    if opts.undo and not opts.inspect:
        args.error("--undo needs --inspect, or use normal recapture to discard the entire label")
    if opts.edit is not None and len(opts.edit) != 1:
        args.error("--edit takes one character")
    if opts.camera:
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        reader = load(*opts.camera)
    else:
        reader = None
    payload, files = read(
        opts.input.read_bytes(),
        opts.input.suffix.lower() == ".eqv",
        reader,
        inspect=opts.inspect,
        edit="" if opts.undo else opts.edit,
    )
    data = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    opts.out_dir.mkdir(parents=True, exist_ok=False)
    for filename, file in {**files, "result.json": data}.items():
        with (opts.out_dir / filename).open("xb") as out:
            out.write(file)
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
