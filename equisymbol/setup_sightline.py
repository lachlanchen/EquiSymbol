"""Set up the shared visual alphabet and verify the full Sightline installation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


def connect(source, target, expected, *, install):
    """Make one immutable alphabet available to both sizes without replacing a file."""
    source, target = Path(source), Path(target)

    def require(path):
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected the verified visual alphabet at {path}")

    require(source)
    if os.path.lexists(target):
        require(target)
        return "available"
    if not install:
        raise FileNotFoundError(
            "Run python -m equisymbol.setup_sightline to set up the visual alphabet"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve(strict=True))
    require(target)
    return "linked"


def alphabet(root, *, install):
    from radial import stream_visual_slots as bank

    meta = bank.ASSETS.read_bytes()
    if sha256(meta).hexdigest() != bank.PIN:
        raise ValueError("Wrong visual alphabet release")
    card = json.loads(meta)["base"]
    name = "tokenizer.json"
    (row,) = (r for r in card["files"] if r["file"] == name)
    # The 8B file has the exact same digest as the file used for the 2B glyph paths.
    return connect(root / name, bank.ROOT / name, row["sha256"], install=install)


def probe():
    from PIL import features
    from equisymbol.visual_dialogue import ink, printed_question, reading, surface
    from equisymbol import sightline_room as app
    from research.stream_runtime import gpu_lock

    if not features.check("raqm"):
        raise RuntimeError("Install Pillow with RAQM for text rendering")
    for name, _ in ink.FACES:
        if not (ink.FONT_HOME / name).is_file():
            raise FileNotFoundError(str(ink.FONT_HOME / name))
    for name, _ in app.FILES.values():
        if not (app.UI / name).is_file():
            raise FileNotFoundError(name)
    if not callable(gpu_lock):
        raise RuntimeError("Model lock not available")
    root = surface.partner()
    eye = printed_question.Eye()
    stream = reading.channel(reading.spelled("Read 林."))
    if reading.restore(stream.assets()).spelling() != "Read 林.":
        raise ValueError("The saved marks cannot be read back")
    return dict(
        camera_parameters=sum(p.numel() for p in eye.model.parameters()),
        vocabulary=root.joint.static,
        glyphs=len(stream.glyphs),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder", help="Use an existing local Qwen3-VL-8B-Instruct snapshot"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files of the pinned release",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify the local installation without adding files",
    )
    args = p.parse_args(argv)
    if args.folder and args.download:
        p.error("Use an existing folder or --download")
    from equisymbol import sightline
    from research.reading_field import fetch

    if args.download:
        fetch.main()
    root, info = sightline.verify(args.folder)
    result = alphabet(root, install=not args.check)
    scale = sum(v["size"] for v in info["files"].values())
    print(
        json.dumps(
            dict(
                source=info["source"],
                revision=info["revision"],
                snapshot_bytes=scale,
                alphabet=result,
                **probe(),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
