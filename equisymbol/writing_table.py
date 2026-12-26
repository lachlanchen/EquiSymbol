"""The reading table with an optional experimental writing alphabet.

This workstation edition restores one locally fitted switch and pointer.
The public reading_table installation has no dependency on private training.
"""

from argparse import ArgumentParser, SUPPRESS
from contextlib import ExitStack
from contextvars import ContextVar
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from . import learned_marks as marks, reading_table as table


class Reader:
    def __init__(self, study, frame):
        self._study = study
        # A normal illustrated reply can consult the full combined edition.
        # The trained switch uses the very same basic shelf as its recorded
        # deployment, without a second database or language model.
        reader = study.reader
        basic = reader.library.regular if reader.library is not None else None
        view = SimpleNamespace(
            _gate=reader._gate,
            _desk=reader._desk,
            columns=reader.columns,
            library=basic,
        )
        self.alphabet = marks.Reader(view, frame)
        self._selection = ContextVar("selected_writer", default=None)

    def __getattr__(self, key):
        return getattr(self._study, key)

    @property
    def about(self):
        core = self._study.about
        layer = self.alphabet
        parts = dict(core["components"], local_alphabet=layer.spec["trainable"])
        return dict(
            core,
            components=parts,
            parameters=sum(parts.values()),
            alphabet=dict(
                frame=layer.model.mode,
                weights=layer.spec["weights"],
                evaluation=marks.RECOUNT,
                limit=marks.inline.LIMIT,
            ),
        )

    def illustrate(self, request, *, arm, limit, **options):
        run = self._selection.get()
        if run is None:
            return self._study.illustrate(request, arm=arm, limit=limit, **options)
        if arm != "original" or "fallback" in run:
            raise ValueError("Choose one trained writer for this reply")
        answer, lost = self.alphabet.respond(
            request, limit=min(marks.inline.LIMIT, limit), **options
        )
        run.update(fallback=lost, limit=min(marks.inline.LIMIT, limit))
        return answer

    def on_request(self, dispatch, key, msg, send):
        """Scope the switch to one explicit request, even across tab errors."""
        if "alphabet" not in msg:
            return dispatch(key, msg, send)
        msg = dict(msg)
        chosen = msg.pop("alphabet")
        if (
            msg.get("op") != "write"
            or msg.get("mode") != "illustrate"
            or msg.get("arm") != "original"
            or msg.get("autobook", False) is not False
            or msg.get("follow", False) is not False
            or chosen not in ("page", "index")
            or chosen != self.alphabet.model.mode
            or not isinstance(msg.get("limit", 192), int)
            or isinstance(msg.get("limit"), bool)
            or not 1 <= msg.get("limit", 192) <= 512
            or self._selection.get() is not None
        ):
            raise ValueError(
                "Select the installed writing alphabet on a new illustrated turn"
            )
        info = dict(self.about["alphabet"])
        token = self._selection.set(info)
        try:
            result = dispatch(key, msg, send)
        finally:
            self._selection.reset(token)
        if "fallback" not in info:
            raise ArithmeticError("The selected writer did not run")
        answer = result["answer"]
        answer["trace"]["alphabet"] = info
        answer["arm"] = chosen.title()
        return result


def controls(data):
    code = data.decode()
    js = (table.desk.ui.UI / "alphabet.js").read_text()
    for key, change in (
        ('ui.zh = navigator.language.toLowerCase().startsWith("zh");', js + "\n{prev}"),
        ("  bookInit();", "  alphabetCheck.checked = false;\n{prev}"),
        ("\n}\nfunction mode(name) {", "\n  alphabetControls();{prev}"),
        (
            "    autobook: openAutomatically(),",
            "{prev}\n    ...(alphabetActive() ? {alphabet:ui.model.alphabet.frame} : {}),",
        ),
    ):
        if code.count(key) != 1:
            raise RuntimeError("Incompatible reader interface")
        code = code.replace(key, change.replace("{prev}", key))
    return code.encode()


class Room(table.Room):
    def __init__(self, writers, *args, **kwargs):
        super().__init__(writers, *args, **kwargs)
        self.script = controls(self.script)

    def dispatch(self, key, msg, send):
        return self.extras.app.on_request(super().dispatch, key, msg, send)


def main(args=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--alphabet", choices=marks.alphabet.MODES, required=True)
    p.add_argument("--folder", type=Path)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--shelf", action="store_true")
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--serve", action="store_true", help=SUPPRESS)
    p.add_argument("--columns", default="auto", choices=("off", "auto", "required"))
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--layout", action="store_true")
    p.add_argument("--auto", action="store_true")
    p.add_argument("--book", type=Path)
    p.add_argument("--index", type=Path)
    a = p.parse_args(args)
    if not 0 <= a.port <= 65535 or (a.index and not a.book):
        p.error("Use a valid port. A page index requires its book.")
    marks.accepted(a.alphabet)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    table.desk.read_card(table.desk.CARD, table.desk.RELEASE)
    detector = (
        table.page_rhythm.Model.load(table.LAYOUT, table.RHYTHM) if a.layout else None
    )
    with ExitStack() as stack:
        app = Reader(
            stack.enter_context(
                table.study.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns)
            ),
            a.alphabet,
        )
        search = None
        if a.book:
            from .open_volume import volume, VolumeReader

            pages = stack.enter_context(volume(a.book))
            search = VolumeReader(app, pages, index=a.index)
        writers = table.desk.Writers(app)
        if a.compiled:
            from .compiled_ink import Compiled

            writers = Compiled(writers)
        with Room(writers, search, a.port, autobook=a.auto, detector=detector) as room:
            print(f"http://127.0.0.1:{room.server_port}/", flush=True)
            try:
                room.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
