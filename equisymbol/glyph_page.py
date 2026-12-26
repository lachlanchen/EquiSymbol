"""Save, edit or ask about an image using only the marks on a white plane."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from equisymbol.visual_dialogue import fragment_page as wire, ink, layout, exchange
from radial.stream_folio import Glyph, png

DETECTOR = (
    Path(__file__).resolve().parents[1]
    / "models/glyph-stream/visual-quotation/layout.safetensors"
)


def read(directory):
    d = Path(directory)
    data = exchange.raw(d / "page.bin", wire.MAX_INDEX)
    _, entries, _ = wire.parse(data)
    records = {"page.bin": data}
    cap = wire.MAX_PACKET
    for i in range(len(entries)):
        k = wire.chunk_name(i)
        packet = exchange.raw(d / k, min(wire.MAX_CHUNK, cap))
        records[k] = packet
        cap -= len(packet)
    return wire.Stream.unpack(records)


def save(out, stream):
    dest = Path(out)
    if dest.exists():
        raise FileExistsError("Choose a new directory for the mark stream")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        for k, v in stream.pack().items():
            (stage / k).write_bytes(v)
        if read(stage) != stream:
            raise ValueError("The saved stream does not reproduce the original marks")
        stage.rename(dest)


def public_detector():
    return layout.detector(path=DETECTOR)


def scan(image, detector=None):
    source = ink.photo(image) if isinstance(image, bytes) else image
    if detector is None:
        detector = public_detector()
    page = layout.read(detector, source)
    result = wire.Stream.extract(page)
    if result.render().tobytes() != source.tobytes():
        raise ValueError("The image does not survive conversion")
    return result


def report(stream):
    return dict(
        size=stream.size,
        proposals=stream.count,
        fragments=len(stream.fragments),
        rgb_sha256=ink.visual_hash(stream.render()),
        words=[
            dict(index=i, box=p.box, line=p.line) for i, p in enumerate(stream.places)
        ],
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="op", required=True)
    for name, about in [
        ("pack", "Turn a photograph into a portable glyph stream"),
        ("render", "Recover the image or a selected view"),
        ("edit", "Replace or remove a proposal, then store a fresh stream"),
        ("ask", "Read the portable stream with the local language model"),
    ]:
        sub = cmds.add_parser(name, help=about)
        sub.add_argument("source", type=Path)
        sub.add_argument("--out", type=Path, required=True)
        if name == "render":
            sub.add_argument("--view", choices=wire.VIEWS, default="complete")
        if name == "edit":
            sub.add_argument("--index", type=int, required=True)
            changes = sub.add_mutually_exclusive_group(required=True)
            changes.add_argument("--mark", type=Path)
            changes.add_argument("--erase", action="store_true")
        if name == "ask":
            sub.add_argument("--question", required=True)
            sub.add_argument(
                "--kind",
                choices=("text", "tokens", "glyphs", "image", "stream"),
                default="text",
            )
            sub.add_argument(
                "--arm", choices=("original", "ink", "plane"), default="ink"
            )
            sub.add_argument("--limit", type=int, default=192)
    a = p.parse_args(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.out.exists():
        p.error("Choose a new output")
    if a.op == "pack":
        source = scan(exchange.raw(a.source, 32 << 20))
        save(a.out, source)
    else:
        source = read(a.source)
        if a.op == "edit":
            mark = (
                None
                if a.erase
                else Glyph.from_image(ink.photo(exchange.raw(a.mark, 32 << 20)))
            )
            image = source.render(changes={a.index: mark})
            source = wire.Stream.extract(layout.Page.take(image, source.places))
            save(a.out, source)
        elif a.op == "render":
            a.out.parent.mkdir(exist_ok=True, parents=True)
            with a.out.open("xb") as f:
                f.write(png(source.render(a.view)))
        else:
            from equisymbol import ilm_reader

            question = (
                read(a.question).layers()
                if a.kind == "stream"
                else exchange.read(a.kind, a.question)
            )
            with ilm_reader.opened(columns="off") as reader:
                info, files = ilm_reader.issue(
                    reader, question, page=source.layers(), arm=a.arm, limit=a.limit
                )
            exchange.save(a.out, info, files)
            print(
                json.dumps(
                    {k: info[k] for k in ("text", "stop", "complete")},
                    ensure_ascii=False,
                )
            )
            return
    print(json.dumps(report(source)))


if __name__ == "__main__":
    main()
