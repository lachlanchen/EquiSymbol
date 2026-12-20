"""Open the evaluated visual reader. Use --books to add the private reference shelf."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import re


RECEIPT = (
    Path(__file__).resolve().parents[1]
    / "evidence/stream-v1/visual-dialogue/reader.json"
)
FORMAT = "equisymbol.reader.1"


@dataclass(frozen=True)
class Edition:
    writer: str
    writing_weights: str | None
    book_weights: str
    characters: str
    mixed: str
    mixed_weights: str
    books_recommended: bool
    mixed_recommended: bool

    def __post_init__(self):
        if self.writer not in ("untouched", "answers", "predict") or self.mixed not in (
            "split",
            "flat",
        ):
            raise ValueError("Unknown visual reader")
        if (self.writer == "untouched") != (self.writing_weights is None):
            raise ValueError("Unexpected writing update")
        pins = [self.book_weights, self.characters, self.mixed_weights]
        if self.writing_weights is not None:
            pins.append(self.writing_weights)
        if any(
            not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{64}", pin)
            for pin in pins
        ):
            raise ValueError("Invalid reader digest")
        if any(
            not isinstance(q, bool)
            for q in (self.books_recommended, self.mixed_recommended)
        ):
            raise ValueError("Missing qualification decision")

    @classmethod
    def checked(cls, path=RECEIPT):
        doc = json.loads(path.read_bytes())
        if doc["format"] != FORMAT or doc["isolation"]["passed"] is not True:
            raise ValueError("The combined reader has not passed the isolation check")
        return cls(**doc["edition"])

    def describe(self, books):
        items = ["Dialogue " + self.writer]
        if books:
            items.append(
                "Illustrated books"
                + ("" if self.books_recommended else " (experimental)")
            )
            items.append(
                "Mixed output "
                + self.mixed
                + ("" if self.mixed_recommended else " (experimental)")
            )
        return " · ".join(items)


@contextmanager
def open_reader(device="cpu", *, books=False, edition=None):
    """Yield the visual model and an optional book reader with the same trunk.

    model.answer(question, page=page) accepts a string, a photograph or a Folio
    for each input. reader.consult(question, mixed=True) asks the illustrated
    reader. It can emit original glyphs without assigning a transcription.
    """
    edition = edition or Edition.checked()
    from .visual_dialogue import runtime

    with runtime.machine(device) as where:
        model = runtime.load(
            edition.writer, device=where, expected=edition.writing_weights
        )
        if books:
            from .visual_dialogue.reference import Reader

            with Reader.open(
                model,
                "adapted",
                expected=edition.book_weights,
                characters=edition.characters,
                mixed=edition.mixed,
                inline_expected=edition.mixed_weights,
            ) as reader:
                yield model, reader
        else:
            yield model, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    ap.add_argument("--port", default=8193, type=int)
    ap.add_argument(
        "--books",
        action="store_true",
        help="Also open the local illustrated edition and mixed writer",
    )
    ap.add_argument(
        "--info",
        action="store_true",
        help="Show the selected weights without opening a model",
    )
    ap.add_argument(
        "--automatic",
        action="store_true",
        help="Read each question and select a writing alphabet (requires --books)",
    )
    args = ap.parse_args()
    if args.automatic and not args.books:
        ap.error("Provide --books with --automatic")
    if not 1024 <= args.port <= 65535:
        ap.error("Choose a port between 1024 and 65535")
    if not RECEIPT.is_file():
        ap.error(
            "No evaluated edition installed. See evidence/stream-v1/visual-dialogue/interface.md"
        )
    edition = Edition.checked()
    print(edition.describe(args.books), flush=True)
    if args.info:
        from dataclasses import asdict

        print(json.dumps(asdict(edition), indent=2))
        return
    from .visual_dialogue.web import Studio

    with open_reader(args.device, books=args.books, edition=edition) as (model, reader):
        automatic = None
        if args.automatic:
            from .visual_dialogue.automatic import Reader as Automatic

            automatic = Automatic.load(reader)
            print("Question-image decision", automatic.about, flush=True)
        with Studio(args.port, model, library=reader, automatic=automatic) as server:
            root = f"http://127.0.0.1:{server.server_port}/"
            print(root, flush=True)
            if reader:
                print(root + "?sample=interleave&lang=zh", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
