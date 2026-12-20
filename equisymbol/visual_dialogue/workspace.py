"""One interactive page, its causal state and the exact answer it produced.

The interface keeps all source and response content in memory. A page edit
starts a new causal context. Browser controls never choose an answer.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png

from . import exchange, ink, plates


def encoded(raw):
    return b64encode(raw).decode("ascii")


def decoded(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty file")
    return b64decode(value, validate=True)


def input_value(item):
    if not isinstance(item, dict) or set(item) != {"kind", "value"}:
        raise ValueError("Supply one input")
    k, x = item["kind"], item["value"]
    if k == "text":
        if not isinstance(x, str) or not x.strip() or len(x) > 8192:
            raise ValueError("Enter up to 8192 characters")
        return x
    if k == "tokens":
        return exchange.pieces(x)
    if k == "image":
        return decoded(x)
    if k == "glyphs":
        return Carrier.receive(lexicon(), decoded(x))
    raise ValueError("Choose an image, text, a token list or an EQG packet")


def flag(request, key):
    v = request.get(key, False)
    if not isinstance(v, bool):
        raise ValueError("Expected a switch")
    return v


def page_view(source):
    if source is None:
        return None
    image = source.picture
    if source.positions is None:
        cells = source.supplied
        places = None
    else:
        cells = source.positions.words
        places = [p.box for p in source.positions.places]
    # Feed the browser exactly the RGB view given to the vision processor.
    return dict(
        image=encoded(png(image)),
        fingerprint=source.hash,
        positions=source.plane.length,
        width=image.width,
        height=image.height,
        count=len(cells),
        boxes=places,
    )


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _mask(pic, rect):
    if (
        not isinstance(rect, list)
        or len(rect) != 4
        or any(not integer(z) for z in rect)
        or not 0 <= rect[0] < rect[2] <= pic.width
        or not 0 <= rect[1] < rect[3] <= pic.height
    ):
        raise ValueError("Select a rectangle inside the page")
    return pic.crop(tuple(rect))


def _body(manifest, assets):
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for name, raw in assets.items():
            z.writestr(name, raw)
        z.writestr(
            "reply.json",
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        )
    return out.getvalue()


class Workspace:
    """One tab. No text is recovered before a question takes the visual path."""

    def __init__(self, model, *, library=None, automatic=None):
        self.model = model
        self.library = library
        self.automatic = automatic
        self.consultation = None
        self.session = model.stream()
        self.revision = 0
        self.last = None
        self.previous = None
        self.turn = 0
        self.original = None

    def close(self):
        self.session.close()
        self.last = self.previous = self.original = None
        self.consultation = None

    def state(self):
        return dict(
            revision=self.revision,
            turn=self.turn,
            can_follow=self.session.history is not None,
            can_restore=self.original is not None,
        )

    def clear(self):
        self.previous = self.last = None
        self.turn = 0
        self.session.forget()

    def source(self):
        page = self.session.source
        if page is None:
            raise ValueError("Open a page first")
        return page

    def load(self, value):
        new = self.model.stream(value)
        self.session.close()
        self.session = new
        self.clear()
        self.original = None

    def edit(self, request):
        source = self.source()
        cells = (
            source.positions.words if source.positions is not None else source.supplied
        )
        i = request["index"]
        if not integer(i) or not 0 <= i < len(cells):
            raise ValueError("Select a mark")
        item = request.get("image")
        replacement = None
        if item is not None:
            replacement = Glyph.from_image(ink.photo(decoded(item)))
        if source.positions is not None:
            self.session.replace({i: replacement})
        else:
            if len(cells) == 1 and replacement is None:
                raise ValueError("The last mark cannot be removed")
            change = () if replacement is None else (replacement,)
            self.session.open(Folio(cells.cells[:i] + change + cells.cells[i + 1 :]))
        if self.original is None:
            self.original = (
                source.positions if source.positions is not None else source.supplied
            )
        self.clear()

    def read(self, request, send):
        question = input_value(request["question"])
        follow = flag(request, "follow")
        typed = flag(request, "typed")
        include = flag(request, "quote")
        limit = request.get("limit", 192)
        if include and (self.model.locator is None or self.session.source is None):
            raise ValueError("A visual selector and source page are required")
        if not integer(limit) or not 1 <= limit <= 512:
            raise ValueError("Use 1 to 512 decisions")
        t = perf_counter()
        first = None

        def draw(i, stroke):
            # This callback runs before receipt of the feedback ID.
            nonlocal first
            if first is None:
                first = perf_counter() - t
            send(
                dict(
                    event="mark",
                    index=i,
                    boundary=stroke.boundary,
                    count=len(stroke.surface),
                    ties=stroke.ties,
                    ink=encoded(exchange.preview(stroke.surface))
                    if len(stroke.surface)
                    else None,
                )
            )

        previous = self.session.history
        pending = self.turn + 1 if follow else 1
        try:
            result = self.session.write(
                question, typed=typed, follow=follow, limit=limit, before_feedback=draw
            )
            ready = perf_counter()
            quote = None
            if include:
                # No generated output or earlier answer is given to this head.
                quote = self.session.quote(result.request, typed=typed, spell=False)
            answer = result.answer
            marks = answer.raw
            data = dict(
                complete=answer.complete,
                stop=answer.stop,
                text=answer.text,
                steps=len(answer.feedback),
                cells=len(answer.displayed.ink),
                fingerprint=answer.displayed.ink.fingerprint,
                opaque=len(answer.displayed.unidentified),
                raw=encoded(exchange.preview(marks)),
                joined=encoded(exchange.preview(answer.displayed.ink)),
                reused=result.reused,
                positions=result.prompt_positions,
                stream_s=ready - t,
                first_s=first,
                follow=follow,
                typed=typed,
                question=None if typed else page_view(result.request),
                quote=None
                if quote is None
                else dict(
                    boxes=quote[1].boxes,
                    image=encoded(exchange.preview(quote[1].original)),
                    opaque=len(quote[2].unidentified),
                ),
            )
        except Exception:
            self.session.history = previous
            raise
        self.turn = pending
        self.last = result, quote
        self.previous = previous if follow else None
        return data

    def consult(self, request, send, *, scan=False):
        if not self.library:
            raise ValueError("No books available in this process")

        def heading(title, table, status):
            send(
                dict(
                    event="letterhead",
                    text=title.text,
                    ink=encoded(exchange.preview(title.displayed.ink)),
                    status=status,
                )
            )

        def draw(i, t, g):
            send(
                dict(
                    event="row",
                    index=t,
                    ink=None if g is None else encoded(png(g.original())),
                )
            )

        def mark(i, t, stroke):
            send(
                dict(
                    event="inline",
                    index=t,
                    boundary=stroke.boundary,
                    ink=encoded(exchange.preview(stroke.surface))
                    if len(stroke.surface)
                    else None,
                )
            )

        mixed = flag(request, "mixed")
        if scan:
            item = plates.quote(
                self.library,
                self.source(),
                input_value(request["question"]),
                mixed=mixed,
                mark_event=mark if mixed else draw,
            )
            data = dict(
                scan=True,
                source=item.source,
                source_boxes=item.rectangles,
                turns=item.leaf.turns,
                status="opened" if item.reply is not None else item.leaf.status,
                elapsed=item.elapsed,
                mixed=mixed,
                question=encoded(png(item.request.picture)) if item.request else None,
            )
        else:
            item = self.library.consult(
                input_value(request["question"]),
                head_event=heading,
                mark_event=mark if mixed else draw,
                mixed=mixed,
            )
            data = dict(
                question=encoded(png(item.request.picture)),
                title=item.title.text,
                titleInk=encoded(exchange.preview(item.title.displayed.ink)),
                status=item.status,
                headStop=item.title.stop,
                mixed=mixed,
                elapsed=item.elapsed,
            )
        if item.reply:
            entry, boxes = (item.board if scan else item.page).render()
            seq = item.reply.packet.ink.cells
            if mixed:
                from .inline_reading import runs

                runs_and_images = list(runs(item.reply, item.page))
                data.update(
                    segments=[p for p, img in runs_and_images],
                    valid=item.reply.valid,
                    patches=[encoded(img) for p, img in runs_and_images],
                    actions=[p["address"] for p, img in runs_and_images],
                )
            else:
                data.update(
                    actions=item.reply.actions,
                    patches=[encoded(png(g.original())) for g in seq],
                )
            data.update(
                page=encoded(png(entry)),
                boxes=boxes,
                stop=item.reply.stop,
                caption=item.page.title,
                index=[
                    dict(label=s.label, field=s.field, addresses=s.addresses)
                    for s in item.page.rows
                ],
            )
        self.consultation = item
        return data

    def file(self, kind):
        if kind in ("book", "marks", "entry", "title", "illustration"):
            item = self.consultation
            if item is None:
                raise ValueError("Ask a dictionary question first")
            if kind == "book":
                manifest, assets = item.export(self.library.about)
                return (
                    "scan.zip" if isinstance(item, plates.Quotation) else "library.zip"
                ), _body(manifest, assets)
            if kind == "title":
                if isinstance(item, plates.Quotation):
                    raise ValueError("An uploaded scan uses no headword")
                return "headword.eqg", item.title.displayed.payload
            if item.reply is None:
                raise ValueError("No page was returned")
            if kind == "illustration":
                return "answer.png", exchange.preview(item.reply.packet.ink)
            if kind == "marks":
                return "marks.eqg", item.reply.packet.payload
            sheet = item.board if isinstance(item, plates.Quotation) else item.page
            return "entry.png", png(sheet.render()[0])
        if kind == "page":
            page = self.source()
            if page.positions is not None:
                return "page.zip", _body(
                    dict(content="positioned/1", image=page.hash), page.positions.pack()
                )
            return "input.eqg", Carrier.make(lexicon(), page.supplied).payload
        if self.last is None:
            raise ValueError("Write a reply first")
        result, quote = self.last
        if kind == "reply":
            manifest, assets = exchange.export(
                self.model, self.session, result, quote=quote
            )
            manifest["turn"] = self.turn
            if quote:
                manifest["quotation"]["reading"] = None
            if self.previous is not None:
                # A history fingerprint binds the applicable context without
                # treating this one-turn export as a standalone replay.
                src = self.previous.content
                ids = json.dumps(src.ids, separators=(",", ":")).encode()
                manifest["history"] = dict(
                    prefix=len(src.ids),
                    ids_sha256=sha256(ids).hexdigest(),
                    planes=[
                        dict(
                            grid=v.grid,
                            patch_sha256=sha256(
                                v.values.contiguous()
                                .view(-1)
                                .view(dtype=torch.uint8)
                                .cpu()
                                .numpy()
                                .tobytes()
                            ).hexdigest(),
                        )
                        for v in src.planes
                    ],
                )
            return "reply.zip", _body(manifest, assets)
        if kind == "output":
            return "answer.eqg", result.answer.displayed.payload
        if kind == "selector" and quote is not None and quote[1].boxes:
            return "quotation.eqg", quote[2].payload
        raise ValueError("No such output")

    def process(self, request, send):
        if not integer(request.get("revision")) or request["revision"] != self.revision:
            raise ValueError("The page has changed. Reload to start a new session.")
        op = request["op"]
        result = {}
        if op == "auto":
            if self.automatic is None:
                raise ValueError("No automatic writer installed")
            decision = self.automatic.choose(
                input_value(request["question"]), self.session.source
            )
            op = decision["operation"]
            request = {
                **request,
                "typed": False,
                "quote": False,
                "mixed": decision["action"] == "compose",
            }
            send(dict(event="decision", **decision))
            result["decision"] = decision
        if op in ("book", "scan"):
            result["consultation"] = self.consult(request, send, scan=op == "scan")
        elif op == "book-reply":
            item = self.consultation
            if item is None or item.reply is None or not len(item.reply.packet.ink):
                raise ValueError("Ask a dictionary question and return marks first")
            self.load(item.reply.packet)
            result["page"] = page_view(self.session.source)
        elif op == "entry":
            item = self.consultation
            if item is None or item.reply is None:
                raise ValueError("No illustrated entry to discuss")
            sheet = item.board if isinstance(item, plates.Quotation) else item.page
            self.load(png(sheet.render()[0]))
            result["page"] = page_view(self.session.source)
        elif op == "ask":
            result["answer"] = self.read(request, send)
        elif op == "forget":
            self.clear()
        elif op == "cell":
            page = self.source()
            cells = (
                page.positions.words if page.positions is not None else page.supplied
            )
            i = request["index"]
            if not integer(i) or not 0 <= i < len(cells):
                raise ValueError("Select a mark")
            cell = cells.cells[i]
            return dict(cell=encoded(png(cell.original())), **self.state())
        elif op == "download":
            name, raw = self.file(request["kind"])
            return dict(name=name, file=encoded(raw), **self.state())
        elif op == "region":
            # Optional manual export is marked separately from model output.
            patch = _mask(self.source().picture, request["rect"])
            mark = Glyph.from_image(patch)
            packet = Carrier.make(lexicon(), Folio((mark,)))
            return dict(
                name="user-region.eqg", file=encoded(packet.payload), **self.state()
            )
        else:
            if op == "open":
                self.load(input_value(request["page"]))
            elif op == "reset":
                self.load(None)
            elif op == "edit":
                self.edit(request)
            elif op == "restore" and self.original is not None:
                self.load(self.original)
            else:
                raise ValueError("Unknown action")
            result["page"] = page_view(self.session.source)
        self.revision += 1
        return dict(**result, **self.state())
