"""Open one visual reader for conversation, illustrated references and books.

Run python -m equisymbol.serve from the project root. Attaching a source,
choosing a fitted course and opening a PDF index are independent decisions.
All models and reference collections stay on the machine.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path

from . import language, lesson_room, read_together
from .read_together import table


class Room(read_together.Room, lesson_room.Room):
    """One HTTP owner. The question, shelf, course and camera share a lock.

    The passage handler finishes in read_together. Ordinary requests go past
    the lesson receipt wrapper to the glyph, book and conversation handlers.
    No writer other than the local one acquires a course history.
    """

    def __init__(self, writers, *args, **options):
        super().__init__(writers, *args, **options)
        try:
            if isinstance(writers, lesson_room.Writers):
                # The persistent detector belongs to the glyph table.
                writers.core._camera = self.word_detector
                self.script = lesson_room.interface(self.script)
        except BaseException:
            self.server_close()
            raise


def options(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, help="Local backbone folder")
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument(
        "--port", type=int, default=8198, help="Loopback port, or 0 to pick a free port"
    )
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--lessons", type=Path, help="Completed local course")
    p.add_argument("--pin", help="Expected SHA-256 of the course fit.json")
    p.add_argument("--book", type=Path, help="PDF or a directory of photographed pages")
    p.add_argument(
        "--index", type=Path, help="Persistent directory for this book's search index"
    )
    p.add_argument(
        "--shelf", action="store_true", help="Also read the private research collection"
    )
    p.add_argument("--columns", choices=("off", "auto", "required"))
    p.add_argument(
        "--layout", action="store_true", help="Offer the learned spacing control"
    )
    p.add_argument(
        "--auto",
        action="store_true",
        help="Predict when a question calls for an illustrated reference",
    )
    p.add_argument(
        "--compiled",
        action="store_true",
        help="Cache repeated writing operations on CUDA",
    )
    p.add_argument(
        "--alphabet",
        choices=("page", "index"),
        help="Optional locally fitted illustrated writer",
    )
    a = p.parse_args(args)
    if not 0 <= a.port <= 65535:
        p.error("Choose a port between 0 and 65535")
    if a.index and a.book is None:
        p.error("Provide --book for --index")
    if a.book and not (
        a.book.is_dir() or (a.book.is_file() and a.book.suffix.lower() == ".pdf")
    ):
        p.error("Provide a local PDF or a page directory")
    if a.pin is not None and (
        a.lessons is None
        or len(a.pin) != 64
        or any(x not in "0123456789abcdef" for x in a.pin)
    ):
        p.error("Provide --lessons and its lower-case SHA-256 for --pin")
    if a.device == "cpu" and (a.compiled or a.lessons):
        p.error("Local lessons and compiled turns require CUDA")
    a.columns = a.columns or ("auto" if a.shelf else "off")
    return a


def assemble(app, edition, compiled):
    """Keep one implementation per request and one private history per tab."""
    writers = table.desk.Writers(app)
    if compiled:
        from .compiled_ink import Compiled

        writers = Compiled(writers)
    if edition:
        parent = language.Model(writers, None)
        course = lesson_room.Writers(parent, edition)
        course.compiled_arms = tuple(
            dict.fromkeys(
                (*course.compiled_arms, *getattr(writers, "compiled_arms", ()))
            )
        )
        return course
    return writers


@contextmanager
def opened(args=None):
    """Open a bounded local session, including optional book and course."""
    a = options(args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import cv2

    with ExitStack() as handles:
        handles.callback(cv2.setNumThreads, cv2.getNumThreads())
        handles.callback(torch.set_num_threads, torch.get_num_threads())
        handles.callback(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        handles.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        handles.callback(
            setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32
        )
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        table.desk.read_card(table.desk.CARD, table.desk.RELEASE)
        edition = lesson_room.Edition.open(a.lessons, a.pin) if a.lessons else None
        detector = (
            table.page_rhythm.Model.load(table.LAYOUT, table.RHYTHM)
            if a.layout
            else None
        )
        if a.alphabet:
            from . import writing_table

            writing_table.marks.accepted(a.alphabet)
        app = handles.enter_context(
            table.study.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns)
        )
        if a.alphabet:
            app = writing_table.Reader(app, a.alphabet)
        search = None
        if a.book:
            from .open_volume import VolumeReader, volume

            pages = handles.enter_context(volume(a.book))
            search = VolumeReader(app, pages, index=a.index)
        writers = assemble(app, edition, a.compiled)
        if edition:
            handles.callback(writers.core.close)
        room = handles.enter_context(
            Room(
                writers,
                search,
                a.port,
                autobook=a.auto,
                detector=detector,
                alphabet=bool(a.alphabet),
            )
        )
        handles.callback(room.core.close)
        yield room


def main(args=None):
    with opened(args) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
