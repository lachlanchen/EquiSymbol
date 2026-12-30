"""One visual page per session. A follow-up is consumed by the same reader."""

from io import BytesIO
from PIL import Image

from radial.stream_folio import png
from . import notice, runtime, pages


class Native:
    def __init__(self, reader, language):
        self.reader = reader
        self.language = language
        self.release = None
        self.lines = None
        self.reset()

    @classmethod
    def open(cls, language):
        from equisymbol import follow_page

        return cls(follow_page.load(language), language)

    def enable_lines(self):
        from equisymbol import desktop_capture, follow_page

        if self.language != "cited":
            raise ValueError("Both cameras need the same reader")
        if self.lines is None:
            self.lines = desktop_capture.load(
                follow_page.RELEASES["printed"], shared=self.reader
            )

    def reset(self):
        self.session = None

    def ask(self, question, page=None, *, lines=False):
        if lines and (page is None or self.lines is None):
            raise ValueError("Choose the English camera on a new page")
        if page is not None:
            from equisymbol.follow_page import Book

            self.reset()
            self.session = (
                Book(self.lines, "printed", page)
                if lines
                else Book(self.reader, self.language, page)
            )
        if self.session is None or self.session.count >= 128:
            raise ValueError("A fresh document is required")
        result = self.session.ask(question)
        tape = self.session
        item = result.record
        if self.release is not None:
            item["reader"] = self.release
        files = tape.files | result.files
        ref = item["evidence"]
        if ref:
            with Image.open(BytesIO(files["page.png"])) as picture:
                files["page-marked.png"] = png(
                    notice.leaf.marked(picture, ref["boxes"])
                )
        role = item["action"]
        denied = role == "declined"
        ready = item["number"] < 128
        record = dict(
            format="EquiSymbol/Study/1",
            mode="study",
            number=item["number"],
            follow=item["number"] > 1,
            ready=ready,
            page=tape.page,
            question=item["question"],
            reading=item,
            sha256={k: pages.sha(v) for k, v in files.items()},
            stop=role,
            complete=not denied,
        )
        return runtime.Envelope(record, files)
