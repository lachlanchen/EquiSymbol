"""Start a local visual conversation. Type a question or supply marks or a photograph."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from .visual_dialogue import flow, reading, runtime, session


@dataclass
class Reader:
    """Keep one visual backbone, with an optional library on the same device."""

    model: session.Model
    books: object | None = None

    def ingest(self, value):
        """Return an editable stream. Raw bytes are an image. A packet keeps its own type."""
        with self.model.lock:
            return reading.take(value, self.model.detector)

    def ask(self, question, *, page=None, sight=False, limit=192, before_feedback=None):
        """Ask without a book lookup. To use a book explicitly call books.find first."""
        return reading.ask(
            self.model,
            question,
            page=page,
            sight=sight,
            limit=limit,
            before_feedback=before_feedback,
        )

    def serve(self, port=8193):
        """Run the same reader in a loopback web application until interrupted."""
        from . import reading_room

        if self.books is None:
            server = reading_room.Room(port, self.model)
        else:
            from . import book_chat

            server = book_chat.Room(port, self.books)
        with server:
            print(f"EquiSymbol · http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


@contextmanager
def open_reader(
    *, model="predict", device="cpu", books=None, replay=False, expected=None
):
    """Acquire the device once. Select replay only for the two measured configurations."""
    if books not in (None, "index", "expanded"):
        raise ValueError("Choose the local index, the expanded edition or no books")
    if replay and (device == "cpu" or model not in ("untouched", "predict")):
        raise ValueError("Replay requires CUDA and the frozen or prediction reader")
    with runtime.machine(device) as d:
        owner = runtime.load(model, device=d, expected=expected)
        if replay:
            owner = flow.Reader(owner)
        shelf = nullcontext()
        if books is not None:
            from .visual_dialogue import consult

            shelf = consult.Books(owner, expanded=books == "expanded")
        with shelf as index:
            yield Reader(owner, index)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    parser.add_argument("--model", choices=runtime.ARMS, default="predict")
    parser.add_argument("--expected", help="Require this SHA-256 of the trained update")
    parser.add_argument("--port", type=int, default=8193)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Reuse the fixed CUDA operations between attention steps",
    )
    parser.add_argument(
        "--books",
        nargs="?",
        const="index",
        choices=("index", "expanded"),
        help="Add the book action if the local reference material is installed",
    )
    opt = vars(parser.parse_args(argv))
    port = opt.pop("port")
    if not 1024 <= port <= 65535:
        parser.error("Choose a local port from 1024 to 65535")
    if opt["replay"] and (opt["device"] == "cpu" or opt["model"] == "answers"):
        parser.error(
            "Choose --device 0 or 1 with --model predict or untouched for --replay"
        )
    with open_reader(**opt) as reader:
        reader.serve(port)


if __name__ == "__main__":
    main()
