"""Make an answer out of visible cells and a fresh observation of those cells.

A photographed column and a selection request need the private page camera.
A standalone EQG packet works in the public installation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
from PIL import Image
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from . import ilm_reader
from .visible_reply import Carrier
from .visual_dialogue import (
    ink,
    ink_writer,
    prompt,
    reading,
    reading_edition,
    surface,
)

MAX_CELLS = 64
CAP = 128


def from_bytes(payload):
    """The questions and the renderer both trust only the received pixels."""
    packet = Carrier.receive(lexicon(), payload)
    if packet.corrections:
        raise ValueError("Resend the original stream")
    return packet


def sheet(folio):
    """White paper with a common viewing scale, independent of glyph identity."""
    if not isinstance(folio, Folio) or len(folio) > MAX_CELLS:
        raise ValueError("Give the reader at most 64 marks at once")
    if not len(folio):
        return Image.new("RGB", (384, 256), "white"), ()
    gap = 24
    cols = min(len(folio), 4)
    rows = (len(folio) + cols - 1) // cols
    width = max(g.width for g in folio.cells)
    height = max(g.height for g in folio.cells)
    zoom = min((960 / cols - gap) / width, (768 / rows - gap) / height)
    dx = max(1, round(zoom * width)) + gap
    dy = max(1, round(zoom * height)) + gap
    out = Image.new("RGB", (max(cols * dx, 128), max(rows * dy, 128)), "white")
    boxes = []
    for k, g in enumerate(folio.cells):
        pic = g.original()
        white = Image.new("RGB", pic.size, "white")
        white.paste(pic, mask=pic.getchannel("A"))
        w, h = (max(1, round(t * zoom)) for t in pic.size)
        x = (out.width - cols * dx) // 2 + (k % cols) * dx + (dx - w) // 2
        y = (out.height - rows * dy) // 2 + (k // cols) * dy + (dy - h) // 2
        out.paste(white.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        boxes.append((x, y, x + w, y + h))
    return out, tuple(boxes)


def query(proc, page, question):
    material = prompt.Plane.prepare(proc, page, prompt.PAGE)
    ask = reading_edition.question(proc, question)
    ids = prompt.script(
        proc.tokenizer, [None, None, prompt.DOUBLE], [material.length, ask.length]
    )
    return prompt.Prompt(ids, (material, ask))


def concatenate(prefix, answer):
    """Commit the physical prefix unchanged at the front of the mixed reply."""
    first = reading.opaque(prefix.payload)
    tail = reading.opaque(answer.payload)
    result = Carrier.make(lexicon(), Folio(first.cells + tail.cells))
    if result.ink.cells[: len(first)] != first.cells:
        raise ArithmeticError("The first emission changed")
    return result


@dataclass(frozen=True)
class Answer:
    prefix: Carrier
    followup: reading.Input
    words: surface.Answer
    positions: int
    packet: Carrier

    def export(self):
        view, bounds = sheet(self.prefix.ink)
        proof, boxes = reading_edition.printed(self.packet)
        files = {
            "prefix.eqg": self.prefix.payload,
            "observed.png": png(view),
            "request.eqg": Carrier.make(lexicon(), self.followup.glyphs).payload,
            "question.png": png(self.followup.picture()),
            "words.eqg": self.words.displayed.payload,
            "marks.eqg": Carrier.make(lexicon(), self.words.raw).payload,
            "answer.eqg": self.packet.payload,
            "answer.png": proof,
        }
        return dict(
            version="visible-prefix/1",
            prefix_length=len(self.prefix.ink),
            order=[g.digest for g in self.prefix.ink.cells],
            positions=self.positions,
            observation=ink.visual_hash(view),
            view_boxes=bounds,
            answer_boxes=boxes,
            words=self.words.record(),
            complete=self.words.complete and bool(self.words.text.strip()),
            files={f: sha256(b).hexdigest() for f, b in files.items()},
        ), files


@torch.inference_mode()
def follow(reader, payload: bytes, ask, *, limit=CAP, before_feedback=None):
    """A new attention state. Nothing about the first call except the packet."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 512:
        raise ValueError("Use a limit between 1 and 512 decisions")
    prefix = from_bytes(payload)
    view, _ = sheet(prefix.ink)
    with reader._gate.turn():
        base = reader._gate.base
        question = base.compose(ask)
        message = query(base.proc, view, question)
        (words,) = ink_writer.write(
            base.net, [message], limit=limit, before_feedback=before_feedback
        )
    full = concatenate(prefix, words.displayed)
    return Answer(prefix, question, words, len(message.ids), full)


@dataclass(frozen=True)
class First:
    status: str
    packet: Carrier | None
    search: dict | None


class ColumnHead:
    """A learned optical selector with no title, transcription or answer table."""

    def __init__(self, camera):
        from radial.stream_illustrator import HERE, restore

        if camera is None or camera.words is None:
            raise ValueError(
                "Reading a historical page requires the fitted column camera"
            )
        self.camera = camera
        self.pointer = restore(
            SimpleNamespace(print_reader=SimpleNamespace(caption=camera.words)),
            HERE,
            "search",
        )

    @property
    def additional(self):
        return sum(t.numel() for t in self.pointer.net.parameters())

    @torch.inference_mode()
    def bind(self, page):
        from radial.stream_drawing import Memory, visual_keys

        leaf = self.camera.read(page)
        memory = None
        if leaf.status == "ready":
            bank = Folio(tuple(it.original.anonymous() for it in leaf.items))
            keys = visual_keys(
                self.pointer.caption_net,
                leaf.plane,
                [it.original.box for it in leaf.items],
            )
            memory = Memory(bank, range(len(bank)), keys)
        return leaf, memory

    @torch.inference_mode()
    def select(self, memory, request):
        from radial.stream_answers import respond

        if memory is None:
            return First("unavailable", None, None)
        signals = self.pointer.signals(reading.take(request).glyphs)
        selection = respond(memory, signals)
        if selection is None:
            return First("unresolved", None, None)
        packet = Carrier.make(lexicon(), selection.visual.strip_labels())
        return First("complete", packet, selection.receipt())


def run(reader, opts):
    meta = dict(system=reader.about)
    if opts.scan is not None:
        head = ColumnHead(reader.columns)
        leaf, memory = head.bind(opts.scan.read_bytes())
        first = head.select(memory, opts.select)
        meta.update(
            camera=leaf.evidence(),
            selection=first.search,
            extra_parameters=head.additional,
        )
        if first.packet is None:
            return dict(meta, status=first.status, complete=False, files={}), {}
        payload = first.packet.payload
    else:
        payload = opts.glyphs.read_bytes()
    result, files = follow(reader, payload, opts.ask, limit=opts.limit).export()
    result.update(meta, status=result["words"]["stop"])
    return result, files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    option = p.add_mutually_exclusive_group(required=True)
    option.add_argument(
        "--glyphs", type=Path, help="Ordered original drawings in an EQG file"
    )
    option.add_argument("--scan", type=Path, help="Local fitted page camera required")
    p.add_argument("--select", help="Drawing request for the photographed page")
    p.add_argument(
        "--ask", required=True, help="Your question about the returned pictures"
    )
    p.add_argument("--limit", type=int, default=CAP)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if (args.scan is not None) != bool(args.select):
        p.error("Use --select with --scan only")
    if args.out.exists():
        p.error("Use a fresh output directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with ilm_reader.opened(columns="required" if args.scan else "off") as reader:
        result, files = run(reader, args)
    args.out.mkdir(parents=True, mode=0o700)
    for name, data in files.items():
        (args.out / name).write_bytes(data)
    (args.out / "answer.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(result.get("words", {}).get("text") or result["status"])


if __name__ == "__main__":
    main()
