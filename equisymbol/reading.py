"""Start a local visual conversation. Type a question or supply marks or a photograph."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

from .visual_dialogue import (
    flow,
    intake,
    photograph,
    paper_view,
    response,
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
            return self.camera.observe(self.ingest(image, page=True))

    def sheet(self, image, *, adaptive=False, budget=768):
        """Inspect source marks or choose an explicit visual budget for a picture."""
        return paper_view.view(self, image, adaptive=adaptive, budget=budget)

    def ingest(self, value, *, page=False):
        """Return an editable stream. Raw bytes are an image. A packet keeps its own type."""
        with self.model.lock:
            return photograph.take(value, self.model, self.camera, page=page)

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
        with self.model.lock:
            return intake.splice(self.model.proc, *parts)

    def read_stream(
        self, *parts, page=None, limit=192, sight=False, before_feedback=None
    ):
        """Answer directly from one or more inputs. Return a turn and the actual routing."""
        reply = self.read(
            *parts, page=page, limit=limit, sight=sight, before_feedback=before_feedback
        )
        return reply.turn, reply.view

    def read(
        self, *parts, page=None, limit=192, sight=False, before_feedback=None
    ) -> response.Response:
        """One independent turn. The result can be inspected, saved or reused."""
        if not parts:
            raise ValueError("Supply a question")
        with self.model.lock:
            q = self.ingest(parts[0]) if len(parts) == 1 else self.compose(*parts)
            source = self.ingest(page, page=True) if page is not None else None
            scene = perception.look(self.camera, q, source, sight=sight)
            with self.model.stream(
                source.visual() if source is not None else None, reuse=False
            ) as stream:
                turn, view = scene.write(
                    stream, limit=limit, before_feedback=before_feedback
                )
                return response.Response(
                    turn,
                    view,
                    dict(getattr(self.model, "about", {})),
                    getattr(stream, "trail", None),
                )

    def serve(self, port=8193, *, interleave=True):
        """Run the same reader in a loopback web application until interrupted."""
        from . import reading_room

        if not interleave and isinstance(self.camera, print_page.Camera):
            raise ValueError("Use the current browser with the public line camera")
        if interleave:
            from . import page_room, stream_room

            browser = page_room if self.books is None else stream_room
            server = browser.Room(port, self)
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


def _edition(model, books, print_mode, selector, expected, interleave=True):
    """Use the downloadable edition unless a private-model option is requested."""
    if model is not None:
        return model
    local = (
        books is not None
        or print_mode == "off"
        or selector is not None
        or expected is not None
        or not interleave
    )
    return "predict" if local else "public"


@contextmanager
def open_reader(
    *,
    model=None,
    device="cpu",
    books=None,
    replay=False,
    continuous=False,
    expected=None,
    print_mode="photo",
    selector=None,
    fast_camera=False,
):
    """Open the public reader by default. Use model="page" for shorter page answers.

    Books, custom selectors, an expected private update or disabling the camera
    select the local prediction reader unless the caller specifies a model.
    """
    model = _edition(model, books, print_mode, selector, expected)
    if books not in (None, "index", "expanded"):
        raise ValueError("Choose the local index, the expanded edition or no books")
    if replay and continuous:
        raise ValueError("Choose either segmented or continuous replay")
    if replay and (
        device == "cpu"
        or model not in ("untouched", "predict", "public", "paired", "page")
    ):
        raise ValueError("Replay needs a compatible CUDA reader")
    if continuous and (
        device == "cpu" or model not in ("untouched", "predict", "public")
    ):
        raise ValueError(
            "Continuous replay needs the original or prediction reader on CUDA"
        )
    if fast_camera and (
        model not in ("public", "page") or device == "cpu" or print_mode != "photo"
    ):
        raise ValueError(
            "Use the shared camera only with a CUDA public or page reader in photo mode"
        )
    lens = None
    if model in ("public", "page"):
        if books or print_mode == "off" or selector is not None or expected:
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
        if model in ("public", "page"):
            from .visual_dialogue import public
            from . import print_choice

            if fast_camera:
                from .camera_device import DeviceEye

                eye = DeviceEye(d)
            else:
                eye = printed_question.Eye()
            lens = print_choice.camera(print_mode, eye)
            owner = public.load(d, lens.eye)
            if model == "page":
                from .visual_dialogue import fitted_page

                owner = fitted_page.activate(owner)
        elif model == "paired":
            from .visual_dialogue import paired

            owner = paired.load(d, expected=expected)
        else:
            owner = runtime.load(model, device=d, expected=expected)
        if replay:
            if model == "page":
                from .visual_dialogue.live_layer import Reader as PageSteps

                owner = PageSteps(owner)
            else:
                owner = flow.Reader(owner)
        elif continuous:
            from .visual_dialogue.continuous import Reader as WholeStep

            owner = WholeStep(owner)
        if model in ("public", "page") and print_mode != "photo":
            n = print_choice.parameter_count(lens)
            owner.about = dict(
                owner.about,
                print_mode=print_mode,
                print_selector=print_choice.DIGEST if n else None,
                parameters=owner.about["parameters"] + n,
                components=dict(owner.about["components"], view_selector=n),
            )
        if fast_camera:
            owner.about = dict(owner.about, detector="line reader on CUDA (float32)")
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
    reply = reader.read(*parts, page=page, limit=limit, sight=sight)
    data = reply.save(out)
    print(
        json.dumps(
            dict(
                text=data["text"],
                complete=reply.complete,
                stop=data["stop"],
                glyphs=str(Path(out) / "answer.eqg"),
                reading=reply.view,
            ),
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    parser.add_argument(
        "--model",
        choices=(*runtime.ARMS, "public", "paired", "page"),
        help="The public reader uses the published camera and original backbone. Page adds a short-answer update only with an attached page. Predict and paired require local training assets.",
    )
    parser.add_argument("--expected", help="Require this SHA-256 of the trained update")
    parser.add_argument("--port", type=int, default=8193)
    parser.add_argument(
        "--fast-camera",
        action="store_true",
        help="Experimental float32 camera on the writer GPU for public and page in photo mode.",
    )
    acceleration = parser.add_mutually_exclusive_group()
    acceleration.add_argument(
        "--continuous",
        action="store_true",
        help="Use one CUDA graph per step with public, predict or untouched",
    )
    acceleration.add_argument(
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
        "--selector",
        help="File for a private reader only. Public and page use the installed selector with --print-mode choice.",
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
    pages = one.add_mutually_exclusive_group()
    pages.add_argument(
        "--page-text", help="Typeset a page directly from your own words"
    )
    pages.add_argument(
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
    typed_page = opt.pop("page_text")
    if typed_page is not None and (
        not parts or not typed_page.strip() or len(typed_page) > 8192
    ):
        parser.error(
            "Use --page-text with a question and a page of 1 to 8192 characters"
        )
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
        if typed_page is not None:
            spec["page"] = typed_page
        elif spec["page"] is not None:
            spec["page"] = file_input("--page", spec["page"])
    interleave = opt.pop("interleave")
    port = opt.pop("port")
    if not 1024 <= port <= 65535:
        parser.error("Choose a local port from 1024 to 65535")
    opt["model"] = _edition(
        opt["model"],
        opt["books"],
        opt["print_mode"],
        opt["selector"],
        opt["expected"],
        interleave,
    )
    if not opt["continuous"]:
        del opt["continuous"]
    elif opt["device"] == "cpu" or opt["model"] not in (
        "untouched",
        "predict",
        "public",
    ):
        parser.error(
            "Continuous replay needs --device 0 or 1 with public, predict or untouched"
        )
    if opt["replay"] and (
        opt["device"] == "cpu"
        or opt["model"] not in ("public", "predict", "paired", "page", "untouched")
    ):
        parser.error(
            "Choose --device 0 or 1 with --model predict, public, paired, page or untouched for --replay"
        )
    if opt["model"] in ("public", "page") and (
        opt["books"]
        or opt["print_mode"] == "off"
        or opt["selector"] is not None
        or opt["expected"]
        or not interleave
    ):
        parser.error(
            "The public editions require the installed line camera and no book, custom selector or adapter override"
        )
    if opt["model"] not in ("public", "page") and (
        opt["print_mode"] == "choice"
    ) != bool(opt["selector"]):
        parser.error("Supply --selector only and always for --print-mode choice")
    if not parts and not interleave and opt["print_mode"] not in ("off", "photo"):
        parser.error("Automatic print choices need the current browser")
    if not opt["fast_camera"]:
        del opt["fast_camera"]
    elif (
        opt["model"] not in ("public", "page")
        or opt["device"] == "cpu"
        or opt["print_mode"] != "photo"
    ):
        parser.error(
            "Use --fast-camera with --model page or public, --device 0 or 1 and --print-mode photo"
        )
    with open_reader(**opt) as reader:
        if parts:
            write_answer(reader, parts, **spec)
        else:
            reader.serve(port, interleave=interleave)


if __name__ == "__main__":
    main()
