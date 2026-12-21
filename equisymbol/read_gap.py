"""Restore a requested square-print glyph using its neighbours on both sides."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_folio import Folio, NotFolio, png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from .visual_dialogue import exchange, ink
from .visual_dialogue import gap_decision as g
from .visual_dialogue.gap_reader import GapReader

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "models/glyph-stream/surprising-ink"


@dataclass
class Scan:
    marks: Folio
    names: tuple
    serif: bool
    mode: str
    layout: dict | None = None

    def __post_init__(self):
        if not 1 <= len(self.marks) <= 8192 or len(self.names) != len(self.marks):
            raise ValueError(
                "A visible nonempty line with a reading per mark is required"
            )


def verified(file, key):
    path = Path(file)
    if not key or sha256(path.read_bytes()).hexdigest() != key:
        raise ValueError("Different reader asset")
    return path


class Reader:
    def __init__(self, net, palette):
        self.net = net.eval().requires_grad_(False)
        self.palette = palette
        self.encoded = self.net.look(torch.as_tensor(palette.images))
        self.camera = None

    @classmethod
    def load(cls):
        from .gap_release import ASSIGNED, ATLAS

        model = GapReader()
        model.load_state_dict(
            load_file(verified(ROOT / "meaning.safetensors", ASSIGNED))
        )
        return cls(model, g.Palette.open(verified(ROOT / "atlas.npz", ATLAS)))

    def recognise(self, marks, preferred=False, mode="glyphs"):
        # Use only the rectangles. Auxiliary string labels never supply an address.
        marks = marks.strip_labels()
        addresses = []
        votes = 0
        for cell in marks.cells:
            ordinary = self.palette.read(cell, False)
            serif = self.palette.read(cell, True)
            if ordinary and serif and ordinary != serif:
                raise ValueError("Unresolved reading")
            addresses.append(self.palette.chars[ordinary or serif] or None)
            votes += int(bool(serif)) - int(bool(ordinary))
        return Scan(
            marks, tuple(addresses), bool(votes > 0) if votes else preferred, mode
        )

    def crop(self, raw):
        from .illustrated_release import POINTER_FIT
        from .visual_dialogue import (
            illustrated_reading as lib,
            subject_patches,
            square_lines,
        )

        photo = ink.photo(raw)
        if self.camera is None:
            study = lib.metadata(lib.STUDY / "fit.json", POINTER_FIT)
            record = lib.metadata(lib.STUDY / "alphabet.json", study["alphabet"])
            library = subject_patches.restore(lib.CACHE, record["digest"])
            table = square_lines.dictionary(library, self.palette)
            self.camera = square_lines.Camera(table, "cpu")
        line = self.camera.read(photo)
        if not line.accepts:
            raise ValueError(
                "No reliable row of square type found. Use the page reader for other layouts."
            )
        return Scan(
            line.stream(photo),
            tuple(x.name for x in line.cells),
            line.serif,
            "camera",
            line.record(),
        )

    def view(self, kind, value, serif=False):
        if kind == "text":
            return self.recognise(ink.typeset(value, serif), serif, "text")
        if kind == "tokens":
            data = json.loads(exchange.raw(value, 1 << 20))
            return self.recognise(
                ink.typeset(exchange.pieces(data), serif), serif, "tokens"
            )
        if kind == "glyphs":
            strip = Carrier.receive(lexicon(), exchange.raw(value, 48 << 20))
            return self.recognise(strip.ink, serif)
        if kind != "image":
            raise ValueError("Unknown presentation")
        raw = exchange.raw(value, 32 << 20)
        try:
            line = Folio.read(raw)
        except NotFolio:
            return self.crop(raw)
        return self.recognise(line, serif, "framed")

    @torch.inference_mode()
    def predict(self, scan, slot, k=5):
        # The network sees only the requested window. The observed glyph is
        # withheld again at the input, even though the causal shift excludes it.
        n = len(scan.marks)
        if (
            not isinstance(slot, int)
            or isinstance(slot, bool)
            or not 1 <= slot <= n
            or not 1 <= k <= min(20, self.palette.n - 1)
        ):
            raise ValueError("Choose a valid 1-based slot and at most 20 candidates")
        pos = slot - 1
        width = self.net.shape.steps
        blocks, choice = g.ownership(n, width)
        start = blocks[choice[pos] // width]
        line = scan.names[start : start + width]
        addr = [self.palette.ids.get(ch, 0) for ch in line]
        addr[pos - start] = 0
        x = self.encoded[int(scan.serif), addr]
        x = torch.cat((x, x.new_zeros((width - len(addr), x.shape[1]))))[None]
        padding = (torch.arange(width) >= len(addr))[None]
        index = torch.tensor([[pos - start]])
        logits = self.net.given(x, padding, index)[0, 0].double()
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Nonfinite prediction")
        prob = logits.softmax(0).numpy()
        ranking = np.argsort(-prob, kind="stable")
        # The unknown class has probability but no named drawing.
        ids = ranking[ranking != 0][:k]
        options = Folio(tuple(self.palette.letter(int(i), scan.serif) for i in ids))
        names = self.palette.line(options, scan.serif)
        if names != ids.tolist():
            raise ValueError("Ink did not round-trip")
        output = scan.marks
        if ranking[0] != 0:
            result = list(scan.marks.cells)
            result[pos] = options.cells[0]
            output = Folio(tuple(result))
        return (
            output,
            options,
            dict(
                slot=slot,
                window=[int(start) + 1, int(start) + len(line)],
                no_drawing=bool(ranking[0] == 0),
                open_probability=float(prob[0]),
                options=[
                    dict(
                        glyph=cell.digest,
                        reading=self.palette.chars[i],
                        probability=float(prob[i]),
                    )
                    for cell, i in zip(options.cells, names, strict=True)
                ],
            ),
        )


def publish(path, scan, proposals):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Supply a fresh output directory")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as base:
        temp = Path(base) / "packets"
        temp.mkdir(mode=0o700)

        def send(tag, line):
            reply = Carrier.make(lexicon(), line)
            (temp / (tag + ".eqg")).write_bytes(reply.payload)
            (temp / (tag + ".png")).write_bytes(png(ink.compose(reply.ink)))
            frames = []
            for i, raw in enumerate(line.pages(columns=24)):
                if len(line.cells) <= 24 and i == 0:
                    name = tag + "-cells.png"
                else:
                    name = f"{tag}-cells-{i+1}.png"
                (temp / name).write_bytes(raw)
                frames.append(name)
            return dict(
                files=frames,
                marks=len(line),
                appearance=line.fingerprint,
                packet=sha256(reply.payload).hexdigest(),
            )

        result = dict(
            mode=scan.mode,
            serif=scan.serif,
            reading=scan.names,
            layout=scan.layout,
            unresolved=sum(letter is None for letter in scan.names),
            source=send("source", scan.marks),
        )
        if proposals:
            answer, options, diagnostic = proposals
            result.update(
                gap=diagnostic,
                alternatives=send("alternatives", options),
                answer=send("answer", answer),
            )
        (temp / "reading.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        temp.rename(path)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    inputs = ("text", "tokens", "glyphs", "image")
    for flag in inputs:
        group.add_argument("--" + flag)
    ap.add_argument(
        "--slot",
        type=int,
        help="One-based location. Omit to cut the input into marks only.",
    )
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    kind = next(name for name in inputs if getattr(a, name) is not None)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Reader.load()
    scan = reader.view(kind, getattr(a, kind), a.serif)
    result = publish(
        a.out, scan, reader.predict(scan, a.slot, a.top) if a.slot is not None else None
    )
    answer = result.get("gap")
    print(
        json.dumps(
            dict(
                mode=scan.mode,
                slots=len(scan.marks),
                reading="".join(x or "□" for x in scan.names),
                requested=answer,
                output=str(a.out / "reading.json"),
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
