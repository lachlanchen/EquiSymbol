"""Read a local reference with the question, original images and a fresh explanation.

Use python -m equisymbol.study_reader --serve --shelf for the local catalogue.
"""

from contextlib import contextmanager
import json

import cv2
import torch

from . import ilm_memory as desk
from .visual_dialogue import entry_vision as vision, reading_edition, exchange


class Reader:
    """Use the exact same underlying reader and conversation ownership."""

    def __init__(self, reader):
        self.reader = reader
        self.library = reader.library
        if self.library is not None:
            self.library = vision.Combined(reader.library, reader._desk.book.book)

    def __getattr__(self, key):
        return getattr(self.reader, key)

    @property
    def about(self):
        return dict(
            self.reader.about,
            study=dict(
                version=1,
                library=self.library is not None,
                operation="Choose reference glyphs and read them before writing the explanation",
            ),
        )

    def illustrate(
        self,
        *parts,
        page=None,
        shelf=False,
        caption="horizontal",
        arm="original",
        limit=192,
        before_feedback=None,
    ):
        if page is not None:
            return self.reader.illustrate(
                *parts,
                page=page,
                shelf=shelf,
                caption=caption,
                arm=arm,
                limit=limit,
                before_feedback=before_feedback,
            )
        if not isinstance(shelf, bool) or (shelf and self.library is None):
            raise ValueError("This local library is unavailable")
        if arm not in ("original", "ink") or caption not in ("horizontal", "spelling"):
            raise ValueError("Use Original or Ink for illustrated entries")
        with self._gate.turn():
            base = self._gate.base
            question = base.compose(*parts)
            view = reading_edition.question(base.proc, question)
            book = self.library if shelf else self._desk.book.book
            answer = vision.issue(
                base.net,
                base.proc,
                view,
                book,
                name="combined" if shelf else "commons",
                limit=limit,
                delta=self._gate.delta if arm == "ink" else None,
                before_feedback=before_feedback,
            )
            return vision.Live(question, answer)


@contextmanager
def opened(device="0", folder=None, *, shelf=False, columns="auto"):
    with desk.base.opened(device, folder, shelf=False, columns=columns) as source:
        if not shelf:
            yield Reader(source)
        else:
            from .visual_dialogue import reference_book

            with reference_book.open_book() as book:
                source.library = book
                try:
                    yield Reader(source)
                finally:
                    source.library = None


def scripts():
    body = desk.scripts().decode()
    change = [
        (
            'if (data.trace.sheet.edition === "commons") {',
            'if (["commons","combined"].includes(data.trace.sheet.edition)) {',
        ),
        (
            "  out.replaceChildren(top);",
            "  out.replaceChildren(top);\n  if (data.sheet) entrySources(out, data);",
        ),
        (
            "  ui.model = d.model;",
            '  ui.model = d.model;\n  $("shelf").checked = Boolean(ui.model.shelf);',
        ),
        (
            '  $("shelf").checked = false;',
            '  $("shelf").checked = Boolean(ui.model?.shelf);',
        ),
        (
            'Local reference index", "使用本地书库',
            'Book and atlas · quote first, then explain", "书库与图集 · 先引用，再解释',
        ),
        (
            'Look up one Chinese character in the atlas.", "从字形图册中查询一个汉字。',
            'Open a character in the public atlas.", "从公共字形图册中查询一个汉字。',
        ),
    ]
    for a, b in change:
        if body.count(a) != 1:
            raise RuntimeError("Incompatible controls")
        body = body.replace(a, b)
    return ((desk.ui.UI / "entry.js").read_text() + "\n" + body).encode()


class Handler(desk.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name == "/reader.js":
            data, mime = scripts(), "text/javascript"
        elif name == "/reader.css":
            data = b"\n".join(
                (desk.ui.UI / k).read_bytes()
                for k in ("reader.css", "tray.css", "entry.css")
            )
            mime = "text/css"
        elif name == "/":
            data = (
                desk.shell()
                .decode()
                .replace("从本地书库中选页", "合用本地书库和图集")
                .replace("Use local book index", "Include local books and dictionary")
                .encode()
            )
            mime = "text/html"
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


class Room(desk.Room):
    def __init__(self, extras, port=8198):
        super().__init__(extras, port)
        self.RequestHandlerClass = Handler


def main(argv=None):
    a = desk.parse(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    desk.read_card(desk.CARD, desk.RELEASE)
    with opened(a.device, a.folder, shelf=a.shelf, columns=a.columns) as r:
        app = desk.Writers(r)
        if a.serve:
            if a.compiled:
                from .compiled_ink import Compiled

                app = Compiled(app)
            with Room(app, 8198 if a.port is None else a.port) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            info, files = app.issue(
                a.arm,
                a.request,
                page=a.page,
                limit=a.limit or 192,
                sight=not a.readback,
                mode=a.mode,
                caption=a.caption,
            )
            exchange.save(a.out, info, files)
            print(
                json.dumps(
                    {
                        k: info[k]
                        for k in ("writer", "status", "stop", "text", "complete")
                        if k in info
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
