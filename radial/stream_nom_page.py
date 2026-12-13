"""Transcribe a photographed vertical page with a lossless, detachable ink layer."""

from __future__ import annotations
from pathlib import Path
import json
import argparse
import cv2
import torch

from .stream_actions import Alphabet, Spellings
from .stream_codec import StreamCodec
from .stream_tape import Joint
from .stream_raster import Tiles
from .stream_exchange import dumps, loads
from .stream_engine import HERE
from .stream_nom_projection import Projection, checked, html, PRIVATE, PUBLIC
from .stream_manuscript import Manuscript
from .stream_vision import image_from


def joint():
    return Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(HERE / "models/glyph-stream/bytes.json")
        )
    )


def decode(src, wire):
    raw = src.read_bytes()
    if src.suffix.lower() == ".eqg":
        return wire.read(loads(raw, wire)).cells, []
    policy = json.loads(
        checked(
            HERE / PUBLIC.parent / "choice.json",
            "56191446a85adef9eaeaf866c4c37b814c23a7d033a2e13a4fb6c5bda8b48446",
        )
    )["policy"]["adapted"]
    detector = Manuscript.load(
        HERE / PRIVATE.parent / "step-3072.safetensors",
        "1ff4505cfd8c8efe185610a9e0c5943b33810db52b1a05c0db17c61057925485",
        policy,
    )
    page = detector(image_from(raw))
    rects = [dict(rect=x.rect, column=x.column) for x in page.boxes]
    return page.glyphs, rects


def save(folder, crops, rects, wire, projection, lang):
    if not crops:
        raise ValueError("No glyphs detected")
    original = dumps(wire.encode(crops.strip_labels()))
    recovered = wire.read(loads(original, wire)).cells
    if recovered.fingerprint != crops.fingerprint:
        raise ArithmeticError("ink changed in transfer")
    record = projection(recovered)
    paper = html(recovered, record, lang=lang)
    folder.mkdir(parents=True, exist_ok=True)
    out = [
        ("page.eqg", original),
        ("ink.html", paper),
        (
            "readings.json",
            (json.dumps(dict(record, boxes=rects), ensure_ascii=False, indent=2) + "\n").encode(),
        ),
    ]
    if any((folder / name).exists() for name, _ in out):
        raise FileExistsError("use a new output directory")
    for name, b in out:
        with (folder / name).open("xb") as f:
            f.write(b)
    return dict(
        crops=len(crops), marked=sum(record["mask"]), source=record["source"], display="ink.html"
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("page", type=Path, help="complete vertical page or unlabelled .eqg")
    a.add_argument("--verified", required=True, help="SHA-256 of the independent recount")
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--lang", choices=["en", "zh"], default="zh")
    p = a.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    opt = Projection.load(p.verified)
    w = joint()
    crops, rects = decode(p.page, w)
    print(json.dumps(save(p.out, crops, rects, w, opt, p.lang)))


if __name__ == "__main__":
    main()
