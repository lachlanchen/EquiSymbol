"""Return editable typeset cells and original drawings from an illustrated book."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import argparse
from time import perf_counter

from . import open_inscription as source
from .visual_dialogue import (
    letterpress as lp,
    library,
    prompt,
    reference,
    session,
    surface,
    exchange,
    web,
    runtime,
)

ROOT = source.ROOT
E = ROOT / "evidence/stream-v1/visual-typesetting"
WEIGHTS = ROOT / ".local/stream-v1/visual-typesetting/omission.safetensors"
LOCAL = "9d959d93fcfa5ca84a1cb29441230f36ea66042626f4b97ace9ef5366f8f5430"
SEARCH = "ef9ff34f0edeb43235355c1f4ce635f2a78167c6ee3f2a3e99a48e072ed00c99"


@dataclass(frozen=True)
class Return:
    raw: object
    packet: object
    parts: tuple
    output: object

    @classmethod
    def check(cls, out, tray):
        pieces = []
        for item in out.inspect(tray):
            p = dict(item)
            if "letters" in p:
                p["letters"] = list(p["letters"])
            p["cells"] = p.pop("count")
            p["source_row"] = p.pop("address")
            pieces.append(p)
        return cls(out.packet.ink, out.packet, tuple(pieces), out)

    @property
    def stop(self):
        return self.output.stop

    @property
    def valid(self):
        return self.stop == "stop" and all(
            p.get("text", "") is not None for p in self.parts
        )

    def record(self):
        return dict(
            parts=self.parts,
            stop=self.stop,
            valid=self.valid,
            actions=self.output.actions,
            lengths=self.output.lengths,
            scores=self.output.scores,
            visible=self.packet.ink.fingerprint,
        )


def restore(model, pin, experimental):
    decision = source.checked(E / "result.json", pin)
    if not (decision["accepted"] or experimental):
        raise ValueError(
            "Experimental mixed writer. Use --experimental for inspection."
        )
    release = source.checked(E / "freeze.json", decision["freeze"])
    check = source.checked(E / "omission.json", release["drop"])
    if (
        check["parent"] != source.BOOK
        or check["arm"] != "omission"
        or check["gpu"]["base"]["sha256"] != model.about["base"]
        or runtime.sha(WEIGHTS) != check["weights"]
    ):
        raise ValueError("Mixed writer weights differ from release")
    from safetensors.torch import load_file

    net = lp.Writer(model.trunk)
    net.load_state_dict(load_file(WEIGHTS), strict=True)
    if sum(p.numel() for p in net.parameters()) != check["parameters"]:
        raise ValueError("Wrong mixed model size")
    return net.eval().requires_grad_(False).to(model.trunk.device), dict(
        law="typeset",
        parameters=check["parameters"],
        weights=check["weights"],
        accepted=decision["accepted"],
    )


class Reader:
    """Share one language model with the existing reader. No scan has anonymous type."""

    def __init__(self, base, writer, extra, *, use_locator=False):
        self.base = base
        self.model = base.model
        self.book = base.book
        self.writer = writer
        self.use_locator = use_locator
        self.about = dict(
            base.about,
            inline=extra,
            typeset_address="pictured" if use_locator else "generated",
        )
        self.about["extra_parameters"] += extra["parameters"]

    def consult(self, question, *, head_event=None, mark_event=None, mixed=True):
        if not mixed:
            return self.base.consult(
                question, head_event=head_event, mark_event=mark_event
            )
        with self.model.lock:
            start = perf_counter()
            m = self.model
            ask = session.show(m.proc, m.detector, question, prompt.ASK)
            seen = perf_counter()
            point = None
            if self.use_locator:
                point, title = self.base.first(ask)
            else:
                (title,) = library.titles(
                    m.trunk, m.proc, [ask.plane], self.base.update
                )
            read = perf_counter()
            page, status = library.read_page(self.book, title)
            if head_event:
                head_event(title, page, status)
            loaded = perf_counter()
            answer = None
            if page is not None:
                tray = lp.Tray.print(page)

                def show(i, j, run):
                    address, cells = tray.receive(run)
                    kind = "word" if cells else ("picture" if address else "stop")
                    mark_event(i, j, surface.Stroke(run, kind, 1))

                jobs = [(ask.plane, library.photograph(m.proc, page), tray)]
                (out,) = lp.generate(
                    m.trunk,
                    m.proc,
                    self.writer,
                    jobs,
                    before_feedback=show if mark_event else None,
                )
                answer = Return.check(out, tray)
            end = perf_counter()
            times = dict(
                camera_s=seen - start,
                read_s=read - seen,
                lookup_s=loaded - read,
                write_s=end - loaded,
                total_s=end - start,
            )
            if self.use_locator:
                from .visual_dialogue.focus import Reading

                return Reading(ask, title, status, page, answer, times, True, point)
            return reference.Consultation(ask, title, status, page, answer, times, True)


@contextmanager
def open_reader(device="cpu", pin=None, *, experimental=False, use_locator=False):
    from . import atlas_reader

    with atlas_reader.reader(device, SEARCH) as (model, public):
        press, extra = restore(model, pin, experimental)
        lp.alphabet()
        yield model, Reader(public, press, extra, use_locator=use_locator)


def material(file):
    """Give the typesetting edition its own source labels on the shared desk."""
    text = (web.FILES / file).read_text()
    if file == "app.js":
        changes = (
            (
                'lang("Written by the model", "模型书写")',
                'lang("Typeset from row ", "原页排字 · 行 ") + entry.segments[i].source_row + " · " + entry.index[entry.segments[i].source_row - 1].label',
            ),
            (
                '"Invalid byte sequence", "不完整的字节序列"',
                '"Uncertain letters are shown as marks", "未能辨认的字保留为图像"',
            ),
            (
                '"Incomplete text at a picture boundary."',
                '"Some printed marks have no unique reading."',
            ),
            ('"出现不完整的文字编码。"', '"部分字形无法唯一辨认。"'),
            (
                '"Model writing and source labels", "模型书写与来源标注"',
                '"Typeset excerpts and original images", "排印摘录和原图"',
            ),
        )
    elif file == "index.html":
        changes = (
            ("模型可以自行写字，也可以摘录图像。", "模型选取书中原图或逐字排印原文。"),
            (
                "The model can write words and quote\n                    original pieces in one answer.",
                "The reader selects whole pictures or returns\n                    their printed words as individual letters.",
            ),
        )
    else:
        raise ValueError("Unknown edition asset")
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("The studio markup has changed")
        text = text.replace(old, new)
    return text.encode()


class Handler(web.Handler):
    def do_GET(self):
        name = self.path.partition("?")[0]
        if name not in ("/", "/app.js"):
            return super().do_GET()
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        body = self.server.material[name]
        self.begin(200, web.ASSETS[name][1], len(body))
        self.wfile.write(body)


class Studio(web.Studio):
    def __init__(self, port, model, **options):
        self.material = {p: material(web.ASSETS[p][0]) for p in ("/", "/app.js")}
        super().__init__(port, model, **options)
        self.RequestHandlerClass = Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="cpu")
    p.add_argument("--expected")
    p.add_argument("--experimental", action="store_true")
    p.add_argument(
        "--locate",
        action="store_true",
        help="Also search for drawings in mixed questions",
    )
    p.add_argument("--serve", type=int)
    p.add_argument("question", nargs="?")
    p.add_argument(
        "--as",
        dest="kind",
        default="text",
        choices=("text", "image", "glyphs", "tokens", "layout"),
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.serve is None and (a.question is None or a.out is None):
        p.error("Supply a question and a new output folder")
    if a.serve is not None and (
        a.out or a.question is not None or not 1024 <= a.serve <= 65535
    ):
        p.error("Supply a user port without a question")
    with open_reader(
        a.device, a.expected, experimental=a.experimental, use_locator=a.locate
    ) as (model, book):
        if a.serve is not None:
            with Studio(a.serve, model, library=book) as srv:
                print(
                    f"http://127.0.0.1:{srv.server_port}/?sample=interleave&lang=zh",
                    flush=True,
                )
                try:
                    srv.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            item = book.consult(exchange.read(a.kind, a.question))
            doc, assets = item.export(book.about)
            exchange.save(a.out, doc, assets)
            print(item.status, item.title.text, item.reply.stop if item.reply else None)


if __name__ == "__main__":
    main()
