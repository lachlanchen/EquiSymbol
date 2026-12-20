"""View the optical decision, underlying paper and returned historical originals."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from . import ordered_history as core, visual_workspace as wire
from .visible_reply import Carrier
from .visual_dialogue import exchange, ink, reference_book

UI = Path(__file__).with_name("timeline_ui")
OBSERVATIONS = core.REPORTS / "illustrated-order"


def load(result, *, browser=None, experimental=False):
    record = json.loads(core.checked(OBSERVATIONS / "result.json", result))
    decision = record["decision"]
    seal = json.loads(core.checked(OBSERVATIONS / "freeze.json", record["freeze"]))
    release = json.loads(core.checked(OBSERVATIONS / "output.json", seal["native"]))
    if release["weights"] != record["weights"] or decision["passed"] != (
        all(decision["checks"].values()) and record["panels"]["fresh"]["n"] >= 64
    ):
        raise ValueError("Unverified joint release")
    if any(
        sha256((core.ROOT / p).read_bytes()).hexdigest() != release["bindings"][p]
        for p in (
            "equisymbol/ordered_history.py",
            "equisymbol/visual_dialogue/visual_order.py",
            "equisymbol/visual_dialogue/volume.py",
            "equisymbol/visual_dialogue/ink.py",
            "equisymbol/visual_dialogue/shape_names.py",
        )
    ):
        raise ValueError("The live reader differs from the measured one")
    approved = False
    if browser is not None:
        web = json.loads(core.checked(OBSERVATIONS / "browser.json", browser))
        for name, want in web["interface"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unexpected source name")
            core.checked(core.ROOT / name, want)
        if web["result"] != result or web["weights"] != record["weights"]:
            raise ValueError("The browser is bound to another result")
        approved = bool(
            web["passed"]
            and decision["passed"]
            and web["counts"]["explicit"]["both"] >= 9
        )
    if not approved and not experimental:
        raise ValueError(
            "Pass a successful --browser digest or use --experimental for inspection"
        )
    reader = core.Reader.load(record["weights"])
    if reader.details != release["reader"]:
        raise ValueError("Unverified runtime")
    return reader, dict(
        **reader.details, approved=approved, held=decision["passed"], release=result
    )


def feed(q):
    if not isinstance(q, dict) or len(q) != 1:
        raise ValueError("Supply one question")
    mode, x = next(iter(q.items()))
    if mode == "text" and isinstance(x, str) and x.strip() and len(x) <= 256:
        return x
    if mode == "image":
        return wire.photograph(x, 4_000_000)
    if mode == "eqg":
        return Carrier.receive(lexicon(), wire.received(x))
    if mode == "tokens":
        return exchange.pieces(x)
    raise ValueError("Use a short question, a photograph or an EQG stream")


def request_ink(value):
    if isinstance(value, bytes):
        return ink.snapshot(value), None
    stream = value.ink if isinstance(value, Carrier) else ink.typeset(value)
    if not 1 <= len(stream) <= 256:
        raise ValueError("Use a shorter question")
    stream = stream.strip_labels()
    return ink.snapshot(stream), Carrier.make(lexicon(), stream)


@torch.inference_mode()
def ask(reader, edition, book, value, *, explicit):
    """Emit first. Read source credits from the chosen rows only after the complete stop."""
    start = perf_counter()
    image, packet = request_ink(value)
    reply = reader.ask(book, image, explicit=explicit)
    assets = {"question.png": png(image)}
    if packet is not None:
        assets["question.eqg"] = packet.payload
    if reply.question.point.crop is not None:
        point = reply.question.point
        assets["focus.png"] = png(point.crop.original())
        assets["focus.eqg"] = Carrier.make(lexicon(), point.stream).payload
    items = []
    page = None
    scores = None
    if reply.response is not None:
        assets["answer.eqg"] = reply.response.payload
        assets["answer.png"] = exchange.preview(reply.response.ink)
        assets["page.png"] = png(reply.page)
        page = dict(title=reply.table.title, size=reply.page.size)
        scores = reply.order.values
        # No associated label, book stage or recognition enters the answer stream.
        for k, (position, glyph) in enumerate(
            zip(reply.locations, reply.response.ink.cells, strict=True)
        ):
            original = reply.table.rows[position - 1]
            x0, y0, x1, y1 = reply.boxes[position - 1]
            if glyph != original.ink or glyph != core.v.Glyph.from_image(
                reply.page.crop((x0, y0, x1, y1))
            ):
                raise ArithmeticError("Payload did not come from the opened page")
            mid = (y0 + y1) // 2
            stem = f"forms/{k+1}"
            files = {
                kind: stem + ext
                for kind, ext in (
                    ("original", ".png"),
                    ("stream", ".eqg"),
                    ("caption", "-strip.png"),
                )
            }
            assets[files["original"]] = png(glyph.original())
            assets[files["stream"]] = Carrier.make(lexicon(), Folio((glyph,))).payload
            assets[files["caption"]] = png(
                reply.page.crop((72, mid - 32, 456, mid + 32))
            )
            address = [
                {
                    name: q[name]
                    for name in (
                        "field",
                        "stage",
                        "source",
                        "title",
                        "id",
                        "sha",
                        "collection",
                    )
                    if name in q
                }
                for q in original.addresses
            ]
            items.append(
                dict(
                    row=position,
                    box=[x0, y0, x1, y1],
                    width=glyph.width,
                    height=glyph.height,
                    files=files,
                    printed=original.label,
                    digest=glyph.digest,
                    book=address,
                    values=scores[position - 1],
                )
            )
    meta = dict(
        model=edition,
        requested="explicit" if explicit else "optical",
        question=ink.visual_hash(image),
        size=image.size,
        reply=reply.record(),
        page=page,
        forms=items,
        scores=scores,
        files={k: sha256(b).hexdigest() for k, b in assets.items()},
        elapsed=perf_counter() - start,
    )
    return meta, assets


class ArchiveDesk:
    def __init__(self, reader, edition, book, base=None):
        self.reader = reader
        self.edition = edition
        self.book = book
        self.base = base

    def submit(self, q):
        if not isinstance(q, dict) or q.get("op") != "timeline":
            if self.base is None:
                raise ValueError("Expected a timeline request")
            return self.base.submit(q)
        if set(q) != {"op", "question", "mode"} or q["mode"] not in (
            "explicit",
            "optical",
        ):
            raise ValueError("Use the optical or explicit history operation")
        about, assets = ask(
            self.reader,
            self.edition,
            self.book,
            feed(q["question"]),
            explicit=q["mode"] == "explicit",
        )
        return dict(record=about, files={k: wire.encoded(v) for k, v in assets.items()})


def mount(server, edition):
    line = (UI / "index.html").read_bytes()
    if edition["approved"]:
        line = line.replace(b'data-review="testing"', b'data-review="ready"')
    if "/see" in server.files:
        line = line.replace(b'href="/see" hidden', b'href="/see"')
        html, mime = server.files["/see"]
        server.files["/see"] = (
            html.replace(
                b"<nav>",
                '<nav><a href="/timeline" data-t="History|字形史">History</a>'.encode(),
                1,
            ),
            mime,
        )
    server.files["/timeline-example.jpg"] = (
        (UI / "water.jpg").read_bytes(),
        "image/jpeg",
    )
    server.files["/timeline"] = line, "text/html; charset=utf-8"
    for name, kind in (("js", "text/javascript"), ("css", "text/css")):
        server.files["/timeline." + name] = (
            (UI / ("timeline." + name)).read_bytes(),
            kind + "; charset=utf-8",
        )


@contextmanager
def serve(reader, edition, book, port=0):
    from .lightbox import Local

    with Local(ArchiveDesk(reader, edition, book), port) as server:
        server.files.clear()
        mount(server, edition)
        server.files["/"] = server.files["/timeline"]
        yield server


def main(argv=None):
    import cv2

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", required=True)
    p.add_argument("--browser")
    p.add_argument("--experimental", action="store_true")
    cmds = p.add_subparsers(dest="action", required=True)
    send = cmds.add_parser("answer")
    input_type = send.add_mutually_exclusive_group(required=True)
    for kind in ("text", "image", "glyphs", "tokens"):
        input_type.add_argument("--" + kind)
    send.add_argument("--out", type=Path, required=True)
    web = cmds.add_parser("serve")
    web.add_argument("--port", type=int, default=0)
    options = p.parse_args(argv)
    reader, card = load(
        options.result, browser=options.browser, experimental=options.experimental
    )
    with reference_book.open_book() as book:
        if options.action == "serve":
            with serve(reader, card, book, options.port) as server:
                print(server.url + "/timeline", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            value = next(
                exchange.read(mode, getattr(options, mode))
                for mode in ("text", "image", "tokens", "glyphs")
                if getattr(options, mode) is not None
            )
            result, assets = ask(reader, card, book, value, explicit=True)
            exchange.save(options.out, result, assets)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
