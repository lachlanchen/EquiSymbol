"""Return a missing four-mark expression without requiring a list of choices."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math
import cv2
import numpy as np
import torch
from safetensors import safe_open
from PIL import Image
from radial.stream_folio import Glyph, Folio
from . import read_gap, read_phrase
from .visual_dialogue import gap_decision as g, phrase_writer as p

HOME = Path.home() / ".cache" / "equisymbol" / "writing-phrases"
PUBLIC = read_gap.BASE / "evidence" / "stream-v1" / "writing-phrases"
EMPTY = Glyph.from_image(Image.new("L", (1, 1), 255)).anonymous()


def frame(cell):
    """A nearly square dark contour enclosing a single large light region."""
    a = np.asarray(cell.original().convert("L"))
    if min(a.shape) < 8 or int(a.max()) - int(a.min()) < 60:
        return False
    _, mask = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, parent = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if parent is None:
        return False
    area = mask.shape[0] * mask.shape[1]
    for j, curve in enumerate(contours):
        k = parent[0, j, 2]
        if k < 0:
            continue
        outside = cv2.contourArea(curve)
        if outside < 0.12 * area:
            continue
        (_, _), (w, h), _ = cv2.minAreaRect(curve)
        if min(w, h) < 0.75 * max(w, h) or outside < 0.78 * w * h:
            continue
        inside = cv2.contourArea(contours[k])
        if inside >= 0.53 * outside:
            return True
    return False


def locate(scan, width):
    try:
        return read_phrase.locate(scan, width)
    except ValueError:
        slots = [i for i, c in enumerate(scan.marks.cells) if frame(c)]
        hits = [
            start
            for j, start in enumerate(slots)
            if j + width <= len(slots) and slots[j + width - 1] == start + width - 1
        ]
        if len(hits) != 1:
            raise ValueError(
                "A single visible gap of hollow squares is required"
            ) from None
        return hits[0] + 1


def checksum(state):
    h = sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def read_state(path, with_table):
    # The reader does not materialise the ablation table in its ordinary path.
    with safe_open(path, framework="pt", device="cpu") as weights:
        return {
            k: weights.get_tensor(k)
            for k in weights.keys()
            if with_table or not k.startswith("table.")
        }


def select(model, book, eye, x):
    output = model(torch.as_tensor([x]), book, eye)
    distribution = p.posterior(output, book)
    decisions = p.top(distribution, book)
    return distribution, decisions, p.margins(distribution, book, decisions)


class Reader(read_gap.Reader):
    def __init__(self, model, palette, book):
        super().__init__(model.reader, palette)
        self.writer = model.eval().requires_grad_(False)
        self.books = [p.Book.open(book, i, palette.n, "cpu") for i in (0, 1)]
        self.eyes = [self.writer.eye(b) for b in self.books]
        self.names = [book["alphabet" + str(i)].tolist() for i in (0, 1)]
        self.known = []
        for f, alphabet in enumerate(self.names):
            if alphabet[: palette.n] != palette.chars or not np.array_equal(
                book["pictures" + str(f)][: palette.n], palette.images[f]
            ):
                raise ValueError("Optical alphabet mismatch")
            self.known.append(
                {g.stamp(ch, f).digest: i for i, ch in enumerate(alphabet) if i}
            )

    @classmethod
    def load(cls, directory=HOME, *, with_table=False, study=None):
        if study is None:
            with (PUBLIC / "service.json").open() as f:
                study = json.load(f)["model"]
        path = Path(directory)
        signed = read_gap.verified(path / "training" / "book.npz", study["book"])
        with np.load(signed, allow_pickle=False) as data:
            bank = {
                k: data[k]
                for k in data.files
                if k.startswith(("alphabet", "pictures", "phrases"))
            }
        lens = g.Palette.open(
            read_gap.verified(read_gap.ROOT / "atlas.npz", study["atlas"])
        )
        state = read_state(path / "writer.safetensors", with_table)
        key = study["complete" if with_table else "retained"]
        if not key or checksum(state) != key:
            raise ValueError("Different reader")
        model = p.Writer(len(bank["phrases0"]), with_table=with_table)
        model.load_state_dict(state, strict=True)
        return cls(model, lens, bank)

    def offered(self, d, bank, f):
        """Probability of complete input ink. An unrecognised option cannot match a blank."""
        if not 1 <= len(bank) <= 256 or any(len(choice.marks) != 4 for choice in bank):
            raise ValueError("Need 1 to 256 four-glyph options")
        book = self.books[f]
        addresses = [
            [
                self.known[f].get(c.anonymous().digest, len(book.pixels))
                for c in line.marks.cells
            ]
            for line in bank
        ]
        slots = [book.index.get(tuple(a), -1) for a in addresses]
        scores = p.options(
            d, torch.tensor([addresses]), torch.tensor([slots]), book.classes
        )
        mass = scores["mixture"][0]
        if torch.isnan(mass).any():
            raise ArithmeticError("Undefined option mass")
        best = int(mass.argmax())
        return dict(
            selected=best + 1,
            tied=int((mass == mass[best]).sum()),
            unsupported=not bool(mass.isfinite().any()),
            log_probabilities=[x if math.isfinite(x) else None for x in mass.tolist()],
        )

    @torch.inference_mode()
    def write(self, scan, slot=None, method="mixture", options=None):
        f = int(scan.serif)
        first = locate(scan, 4) if slot is None else slot
        field = read_phrase.field(scan.names, first, 4, 64, self.palette.ids)
        d, proposals, margins = select(self.writer, self.books[f], self.eyes[f], field)
        if method not in proposals:
            raise ValueError("That output path is unavailable")
        if not all(bool(t.isfinite().all()) for t in margins.values()):
            raise ArithmeticError("Invalid margins")
        marks = proposals[method][0].tolist()
        tiles = Folio(
            tuple(g.stamp(self.names[f][j], f) if j else EMPTY for j in marks)
        )
        partial = [self.names[f][j] if j else None for j in marks]
        # Retain the original boxes and all non-gap ink. Packet decoding now
        # needs neither the bank nor the word labels.
        answer = Folio(
            scan.marks.cells[: first - 1] + tiles.cells + scan.marks.cells[first + 3 :]
        )
        info = dict(
            method=method,
            first=first,
            width=4,
            detected=slot is None,
            unknown_context=field.count(0) - 4,
            word="".join(partial) if all(partial) else None,
            reading=partial,
            open=marks.count(0),
            marks=[ch.digest for ch in tiles.cells],
            log_margin=float(margins[method][0]),
            open_prior=float(torch.sigmoid(-d.weight[0])),
            observed=tuple(marks) in self.books[f].index,
        )
        if options is not None:
            choice = self.offered(d, options, f)
            tiles = options[choice["selected"] - 1].marks.strip_labels()
            answer = Folio(
                scan.marks.cells[: first - 1]
                + tiles.cells
                + scan.marks.cells[first + 3 :]
            )
            info = dict(
                mode="offered",
                first=first,
                width=4,
                detected=slot is None,
                free=info,
                **choice,
            )
        return answer, tiles, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    views = parser.add_mutually_exclusive_group(required=True)
    for name in ("text", "tokens", "image", "glyphs"):
        views.add_argument("--" + name)
    parser.add_argument(
        "--slot", type=int, help="optional first position to overwrite, starting at one"
    )
    parser.add_argument("--serif", action="store_true")
    parser.add_argument(
        "--single", action="store_true", help="use the one-mark head instead"
    )
    parser.add_argument(
        "--choices",
        nargs="+",
        help="optional list of printed strings for a supplied choice test",
    )
    parser.add_argument("--model", type=Path, default=HOME)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.choices and args.single:
        parser.error("Choices require the four-glyph reader.")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Reader.load(args.model)
    route = next(
        v for v in ("text", "tokens", "image", "glyphs") if getattr(args, v) is not None
    )
    scan = reader.view(route, getattr(args, route), args.serif)
    if args.single:
        response = reader.predict(
            scan, locate(scan, 1) if args.slot is None else args.slot
        )
    else:
        bank = (
            [reader.view("text", v, scan.serif) for v in args.choices]
            if args.choices
            else None
        )
        response = reader.write(scan, args.slot, options=bank)
    outcome = read_gap.publish(args.out, scan, response)
    print(
        json.dumps(
            dict(answer=str(args.out / "answer.eqg"), gap=outcome["gap"]),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
