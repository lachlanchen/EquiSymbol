"""Start a local visual conversation. Type a question or supply marks or a photograph."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

from .visual_dialogue import (
    flow,
    perception,
    printed_question,
    print_page,
    reading,
    runtime,
    session,
)


@dataclass
class Reader:
    """Keep one visual backbone, with an optional library on the same device."""

    model: session.Model
    books: object | None = None
    camera: perception.Camera | None = field(default_factory=perception.Camera)

    def observe(self, image):
        """Inspect actual rectified cuts and the proposed spelling, without generation."""
        with self.model.lock:
            if self.camera is None:
                raise ValueError("Open the reader with its line layer enabled")
            return self.camera.observe(self.ingest(image))

    def ingest(self, value):
        """Return an editable stream. Raw bytes are an image. A packet keeps its own type."""
        with self.model.lock:
            return print_page.take(value, self.model.detector, self.camera)

    def ask(self, question, *, page=None, sight=False, limit=192, before_feedback=None):
        """Ask without a book lookup. To use a book explicitly call books.find first."""
        turn, _ = self.read_stream(
            question,
            page=page,
            sight=sight,
            limit=limit,
            before_feedback=before_feedback,
        )
        return turn

    def compose(self, *parts):
        """Insert images and writing into one anonymous, editable stream."""
        from .visual_dialogue import mixed

        return mixed.splice(*parts)

    def read_stream(
        self, *parts, page=None, limit=192, sight=False, before_feedback=None
    ):
        """Answer directly from one or more inputs. Return a turn and the actual routing."""
        if not parts:
            raise ValueError("Supply a question")
        with self.model.lock:
            q = self.ingest(parts[0]) if len(parts) == 1 else self.compose(*parts)
            source = self.ingest(page) if page is not None else None
            scene = perception.look(self.camera, q, source, sight=sight)
            with self.model.stream(
                source.visual() if source is not None else None, reuse=False
            ) as stream:
                return scene.write(stream, limit=limit, before_feedback=before_feedback)

    def serve(self, port=8193, *, interleave=True):
        """Run the same reader in a loopback web application until interrupted."""
        from . import reading_room

        if not interleave and isinstance(self.camera, print_page.Camera):
            raise ValueError("Use the current browser with the public line camera")
        if interleave:
            from . import stream_room

            server = stream_room.Room(port, self)
        elif self.books is None:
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
    *,
    model="predict",
    device="cpu",
    books=None,
    replay=False,
    expected=None,
    print_mode="photo",
    selector=None,
):
    """Acquire the device once. Select replay only for the two measured configurations."""
    if books not in (None, "index", "expanded"):
        raise ValueError("Choose the local index, the expanded edition or no books")
    if replay and (device == "cpu" or model not in ("untouched", "predict", "public")):
        raise ValueError("Replay requires CUDA and the frozen or prediction reader")
    lens = None
    if model == "public":
        if books or print_mode != "photo" or selector or expected:
            raise ValueError(
                "The public edition uses its own line camera, pinned backbone and no private updates or books"
            )
    elif print_mode != "off":
        weights = (
            printed_question.Selector.load(selector) if selector is not None else None
        )
        lens = perception.Camera(print_mode, selector=weights)
    elif selector is not None:
        raise ValueError("Select choice to use fitted reading weights")
    with runtime.machine(device) as d:
        if model == "public":
            from .visual_dialogue import public

            lens = print_page.Camera(eye=printed_question.Eye())
            owner = public.load(d, lens.eye)
        else:
            owner = runtime.load(model, device=d, expected=expected)
        if replay:
            owner = flow.Reader(owner)
        shelf = nullcontext()
        if books is not None:
            from .visual_dialogue import consult

            shelf = consult.Books(owner, expanded=books == "expanded")
        with shelf as index:
            yield Reader(owner, index, lens)


class Segment(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        inputs = list(getattr(namespace, self.dest) or ())
        if len(inputs) >= 32:
            parser.error("Use at most 32 pieces of a question")
        inputs.append((option_string, values))
        setattr(namespace, self.dest, inputs)


def file_input(flag, value):
    import json
    from pathlib import Path

    if flag == "--text":
        return value
    if flag == "--tokens":
        return reading.exchange.pieces(json.loads(reading.exchange.raw(value, 1 << 20)))
    if flag == "--glyphs" or (flag == "--page" and value.lower().endswith(".eqg")):
        return reading.opaque(reading.exchange.raw(value, 48 << 20))
    if flag == "--page" and Path(value).is_dir():
        return reading.folder(value)
    return reading.exchange.raw(value, 32 << 20)


def write_answer(reader, parts, *, page, out, limit, sight):
    """Render and save the complete unedited answer. Refuse to overwrite old turns."""
    import json
    from pathlib import Path

    if Path(out).exists():
        raise FileExistsError("Choose a fresh output directory")
    turn, view = reader.read_stream(*parts, page=page, limit=limit, sight=sight)
    data, assets = turn.export(reader.model)
    data["reading"] = view
    reading.exchange.save(out, data, assets)
    print(
        json.dumps(
            dict(
                text=data["text"],
                complete=turn.result.answer.complete,
                stop=data["stop"],
                glyphs=str(Path(out) / "answer.eqg"),
                reading=view,
            ),
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    parser.add_argument(
        "--model",
        choices=(*runtime.ARMS, "public"),
        default="predict",
        help="Use public with the published camera and original backbone. Other variants require local fitted assets.",
    )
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
    parser.add_argument(
        "--interleave",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep high-resolution pictures inside a typed or saved stream",
    )
    parser.add_argument(
        "--print-mode",
        default="photo",
        choices=("photo", "off", *printed_question.VIEWS[1:], "choice"),
        help="Read pictures with the original vision path and save automatic cuts (photo). Off skips character cuts. Other routes are experimental.",
    )
    parser.add_argument(
        "--selector", help="Local selector.npz for experimental print mode choice"
    )
    one = parser.add_argument_group("Answer once instead of opening the browser")
    for name, help_text in (
        ("--text", "Type a question or part of one"),
        ("--image", "Read an image alone or insert it here"),
        ("--glyphs", "Read a saved EQG strip"),
        ("--tokens", "Load a native or Qwen token file"),
    ):
        one.add_argument(
            name, dest="parts", action=Segment, metavar="VALUE", help=help_text
        )
    one.add_argument(
        "--page",
        help="Keep a separate photograph, EQG strip or positioned page beside the request",
    )
    one.add_argument("--out", help="Write a complete turn to a new folder")
    one.add_argument("--limit", type=int, help="Answer decision budget, from 1 to 1024")
    one.add_argument(
        "--sight",
        action="store_true",
        help="Project the entire question as a single picture",
    )
    opt = vars(parser.parse_args(argv))
    parts = opt.pop("parts")
    spec = {k: opt.pop(k) for k in ("page", "out", "limit", "sight")}
    if not parts and any(x is not None and x is not False for x in spec.values()):
        parser.error("Supply a question using --text, --image, --glyphs or --tokens")
    if parts:
        if not spec["out"] or opt["books"]:
            parser.error(
                "A single turn needs --out. Use --page to provide a source. --books opens the browser library"
            )
        if spec["limit"] is None:
            spec["limit"] = 192
        if not 1 <= spec["limit"] <= 1024:
            parser.error("Use 1 to 1024 decisions")
        parts = [file_input(*part) for part in parts]
        if spec["page"] is not None:
            spec["page"] = file_input("--page", spec["page"])
    interleave = opt.pop("interleave")
    port = opt.pop("port")
    if not 1024 <= port <= 65535:
        parser.error("Choose a local port from 1024 to 65535")
    if opt["replay"] and (opt["device"] == "cpu" or opt["model"] == "answers"):
        parser.error(
            "Choose --device 0 or 1 with --model predict, public or untouched for --replay"
        )
    if opt["model"] == "public" and (
        opt["books"]
        or opt["print_mode"] != "photo"
        or opt["expected"]
        or not interleave
    ):
        parser.error(
            "Use --model public with the current browser and no book, print or adapter overrides"
        )
    if (opt["print_mode"] == "choice") != bool(opt["selector"]):
        parser.error("Supply --selector only and always for --print-mode choice")
    if not parts and not interleave and opt["print_mode"] not in ("off", "photo"):
        parser.error("Automatic print choices need the current browser")
    with open_reader(**opt) as reader:
        if parts:
            write_answer(reader, parts, **spec)
        else:
            reader.serve(port, interleave=interleave)


if __name__ == "__main__":
    main()
