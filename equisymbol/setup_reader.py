"""Install or verify the public visual reader. Only --download uses a network."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from radial import stream_visual_slots as base
from radial.stream_shelf import file_hash


def release():
    raw = base.ASSETS.read_bytes()
    if sha256(raw).hexdigest() != base.PIN:
        raise ValueError("Different model manifest")
    data = json.loads(raw)["base"]
    if data["repo"] != "Qwen/Qwen3-VL-2B-Instruct" or data["revision"] != base.REV:
        raise ValueError("Unexpected public snapshot")
    return data


def snapshot(path):
    meta = release()
    return {item["file"]: path / item["file"] for item in meta["files"]}


def verify(source):
    files = snapshot(source)
    for rec in release()["files"]:
        f = files[rec["file"]]
        if (
            not f.is_file()
            or f.stat().st_size != rec["bytes"]
            or file_hash(f) != rec["sha256"]
        ):
            raise ValueError(f"Missing or different public file: {f.name}")
    return files


def mount(source, destination):
    """Publish all verified links at once. Never change an earlier installation."""
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination} exists. Use --check to verify it")
    files = verify(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        folder = Path(temporary) / "snapshot"
        folder.mkdir()
        for name, f in files.items():
            (folder / name).symlink_to(f.resolve(strict=True))
        folder.rename(destination)
    return files


def check():
    import torch
    from radial.ilm.tokens import lexicon
    from radial.stream_image_input import Optical
    from .visual_dialogue import ink, surface

    torch.set_num_threads(1)
    # The exact output alphabet and line reader are as important as the language model.
    sensor = Optical.load()
    lexicon()
    for k in range(len(ink.FACES)):
        ink.face(k)
    decoder = surface.partner()
    return dict(
        optical_parameters=sum(p.numel() for p in sensor.parameters()),
        glyph_paths=len(decoder.offset),
        fonts=len(ink.FACES),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    one = p.add_mutually_exclusive_group(required=True)
    one.add_argument(
        "--check", action="store_true", help="Check all local assets offline"
    )
    one.add_argument("--folder", type=Path, help="Link an existing Qwen snapshot")
    one.add_argument(
        "--download",
        action="store_true",
        help="Fetch the pinned public snapshot in the Hugging Face cache once and link it",
    )
    args = p.parse_args(argv)
    meta = release()
    if args.check or (args.download and os.path.lexists(base.ROOT)):
        files = verify(base.ROOT)
    else:
        path = args.folder
        if args.download:
            from huggingface_hub import snapshot_download

            path = Path(
                snapshot_download(
                    meta["repo"],
                    revision=meta["revision"],
                    allow_patterns=list(snapshot(base.ROOT)),
                )
            )
        files = mount(path, base.ROOT)
    print(
        json.dumps(
            dict(
                backend=meta["repo"],
                revision=base.REV,
                mounted=len(files),
                bytes=sum(f.stat().st_size for f in files.values()),
                **check(),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
