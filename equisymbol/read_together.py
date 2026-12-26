"""Open the visual reader with one local owner for chat, passages and pictures."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
import os

from . import glyph_table, language, passage
from .glyph_table import table
from .visual_dialogue import workspace

ASSETS = Path(__file__).with_name("ilm_ui")


def script(original):
    """Extend the public glyph tab without a second copy of its client."""
    code = original.decode()
    js = (ASSETS / "passage.js").read_text()
    changes = [
        ("async function submit() {", "async function submit(whole = false) {"),
        (
            "const d = await call(body, (item) => event(item, frame));",
            "const d = await call(whole ? asPassage(body) : body, (item) => event(item, frame));",
        ),
        (
            "  out.replaceChildren(top);",
            "  out.replaceChildren(top);\n  if (data.reading) showSheet(out, data.reading, entry.urls);",
        ),
        ("  const busy = ui.busy;", "  const busy = ui.busy;\n  spanControls();"),
        (
            'ui.zh = navigator.language.toLowerCase().startsWith("zh");',
            js + '\nui.zh = navigator.language.toLowerCase().startsWith("zh");',
        ),
    ]
    for key, replacement in changes:
        if code.count(key) != 1:
            raise RuntimeError("Unexpected page controls: " + key)
        code = code.replace(key, replacement)
    return code.encode()


def read_answer(core, tab, msg):
    """A new, self-contained reading. No dialogue or earlier passage prefix."""
    if (
        msg.get("tab") != tab.token
        or not workspace.integer(msg.get("version"))
        or msg["version"] != tab.epoch
    ):
        raise ValueError("The page changed. Ask again.")
    if (
        msg.get("op") != "passage"
        or set(msg) - {"op", "tab", "version", "input", "caption"}
        or (
            "input" in msg
            and (
                "caption" in msg
                or not isinstance(msg["input"], dict)
                or msg["input"].get("kind") != "text"
            )
        )
    ):
        raise ValueError("Type a question or use the attachment.")
    page = tab.slot["page"]
    if page is None:
        raise ValueError("Add a passage first.")
    tick = monotonic()
    question = table.desk.ui.reading_desk.question(tab, msg)
    # Complete the original transmission and re-enter the verified source API.
    reply = passage.read(core, page, question)
    r = reply.report
    encoded = workspace.encoded
    info = dict(
        stream=encoded(reply.eqg),
        png=encoded(reply.png),
        text=reply.text,
        size=len(reply.glyphs),
        count=len(r["feedback"]),
        hash=reply.glyphs.fingerprint,
        complete=r["valid"],
        stop=reply.stop,
        arm=r["writer"],
        mode="ask",
        route="passage",
        seconds=monotonic() - tick,
        first=None,
        trace=dict(answer=r, boxes=r["boxes"]),
        reading=dict(
            page=encoded(reply.files["sheet.png"]),
            view=encoded(reply.files["view.png"]),
            decisions=encoded(reply.files["decisions.eqg"]),
        ),
    )
    # The prior tab stays usable if any render, check or forward call fails.
    tab.reset()
    tab.slot["question"] = question
    return tab.state() | dict(answer=info)


class Room(glyph_table.Room):
    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        try:
            self.script = script(self.script)
            self.style += b"\n" + (ASSETS / "passage.css").read_bytes()
            self.core = language.Model(self.extras, self.word_detector)
        except BaseException:
            self.server_close()
            raise

    def dispatch(self, key, msg, send):
        if msg["op"] != "passage":
            return super().dispatch(key, msg, send)
        # Same session, model, detector and serialization as a dialogue turn.
        with self.lock:
            if key not in self.tabs:
                raise ValueError("This tab has expired.")
            stamp, tab = self.tabs[key]
            if monotonic() - stamp > 1200:
                self.tabs.pop(key)[1].close()
                raise ValueError("This tab has expired.")
            self.tabs.move_to_end(key)
            try:
                return read_answer(self.core, tab, msg)
            finally:
                self.tabs[key] = (monotonic(), tab)


def main(args=None):
    import cv2
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument(
        "--auto",
        action="store_true",
        help="Decide when to open the reference on an unattached question",
    )
    p.add_argument(
        "--shelf", action="store_true", help="Use the installed private book index"
    )
    p.add_argument(
        "--layout",
        action="store_true",
        help="Use the trained spacing decision for photos",
    )
    p.add_argument("--columns", choices=("off", "auto", "required"), default="auto")
    a = p.parse_args(args)
    if not 0 <= a.port <= 65535:
        p.error("Choose a valid port")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    table.desk.read_card(table.desk.CARD, table.desk.RELEASE)
    detector = (
        table.page_rhythm.Model.load(table.LAYOUT, table.RHYTHM) if a.layout else None
    )
    with ExitStack() as stack:
        app = stack.enter_context(
            table.study.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns)
        )
        room = stack.enter_context(
            Room(
                table.desk.Writers(app),
                None,
                a.port,
                autobook=a.auto,
                detector=detector,
            )
        )
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
