"""A local read, quote and translate session on one reusable stream interface."""

from dataclasses import dataclass
import json
from pathlib import Path
from hashlib import sha256
from time import perf_counter

from tools.read_glyphs import Reader, Reading
from equisymbol.paired_stream import PairedStrip
from . import addresses as a
from .runtime import Engine, INDEX, BUNDLE


@dataclass(frozen=True)
class Answer:
    source: Reading
    question: Reading | None
    reply: Reading | None
    report: dict

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.source.save(path / "input")
        if self.question:
            self.question.save(path / "question")
        if self.reply and self.reply is not self.source:
            self.reply.save(path / "answer")
        (path / "trace.json").write_text(
            json.dumps(self.report, indent=2, ensure_ascii=False) + "\n"
        )


class Desk:
    """One foreground workstation. The browser and shell share this implementation."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        multiple=True,
        replace=None,
        progress=None,
    ):
        if operation not in ("read", "translate", "answer"):
            raise ValueError("Choose read, translate or answer")
        if operation == "answer" and question is None:
            raise ValueError("Add a question")
        t = perf_counter()
        if (
            operation == "translate"
            and isinstance(page, Path)
            and page.suffix.lower() == ".txt"
        ):
            if page.stat().st_size > 16 << 20:
                raise ValueError("Use a file up to 16 MiB")
            page = page.read_text("utf-8")
        if operation == "translate" and isinstance(page, str):
            page = a.printed(page)
        original = self.reader.read(page)
        source = PairedStrip.loads(original.eqr)
        q = self.reader.read(question) if operation == "answer" else None
        start = perf_counter()
        info = dict(
            operation=operation,
            reader=self.reader.model,
            page_cells=len(source),
            input_sha256=sha256(original.eqr).hexdigest(),
            reading_seconds=start - t,
        )
        reply = None
        if operation == "translate":
            result = self.writer.respond(
                original.eqr, multiple=multiple, replace=replace, progress=progress
            )
            info["translation"] = result.trace
            if result.packet is not None:
                reply = self.reader.read(result.packet)
                if reply.eqr != result.packet or reply.text != result.text:
                    raise ValueError(
                        "The bilingual reader could not recover the written stream"
                    )
        elif operation == "read":
            reply = original
        else:
            # The same surface is the only context. Preserve the two selected
            # visual layers and check their physical addresses.
            reply = self.reader.read(original.eqr, q.eqr)
            i, j = reply.record["bounds"]
            # The JS and Python encoders may use different deflate block boundaries.
            # Compare every original and proposed RGBA cell at its actual address.
            if source.select(i, j) != PairedStrip.loads(reply.eqr):
                raise ValueError("The selected ink changed on the way back")
            info.update(
                question_cells=reply.record["question"]["count"],
                bounds=[i, j],
                question_sha256=sha256(q.eqr).hexdigest(),
            )
        info.update(
            seconds=perf_counter() - t,
            reply_sha256=sha256(reply.eqr).hexdigest() if reply else None,
            status="shown" if reply else "empty",
        )
        return Answer(original, q, reply, info)


class Session:
    def __init__(self, root=BUNDLE, index=INDEX):
        self.root = root
        self.index = index

    def __enter__(self):
        engine = Engine.load(self.root, self.index)
        self.scanner = Reader()
        return Desk(self.scanner.__enter__(), engine)

    def __exit__(self, *args):
        return self.scanner.__exit__(*args)
