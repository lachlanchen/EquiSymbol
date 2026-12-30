"""One loopback process for a visual conversation, source inspection and books."""

from __future__ import annotations
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import compare_digest, token_hex
from time import monotonic

from . import (
    anchors,
    books,
    page_dialogue as conversation,
    desk,
    library,
    pages,
    placed,
    runtime,
    session,
)


PACKAGE = "f7080eb018cb2e3541b9bbaf6cf8484790f1bd71de447f397558a138afe01f07"
TTL = 120
PUBLIC = {
    "/": ("room.html", "text/html"),
    "/room.css": ("room.css", "text/css"),
    "/room.js": ("room.js", "text/javascript"),
    "/papers": ("papers.html", "text/html"),
    "/papers.js": ("papers.js", "text/javascript"),
    "/papers.css": ("papers.css", "text/css"),
    "/desk": ("desk.html", "text/html"),
    "/library": ("books.html", "text/html"),
}


def sha_file(p):
    with p.open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest():
    path = library.ROOT / "evidence/stream-v1/document-eye/package.json"
    if sha_file(path) != PACKAGE:
        raise ArithmeticError("Changed document reader release")
    return json.loads(path.read_bytes())["files"][runtime.NAME]


class Route(books.Route):
    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send({}, 403)
        url = self.path.partition("?")[0]
        if url == "/room":
            return self.send(self.server.capabilities)
        if self.server.capabilities["about"].get("only") in (
            "receipt",
            "study",
        ) and url not in ("/", "/room.css", "/room.js", "/model"):
            return self.send({}, 404)
        if url in PUBLIC:
            if url.startswith("/papers") and not self.server.capabilities.get("papers"):
                return self.send({}, 404)
            if url == "/library" and self.server.library is None:
                return self.send({}, 404)
            key, kind = PUBLIC[url]
            path = Path(__file__).with_name(key)
            if url == "/desk":
                nav = '<a href="/">Conversation · 对话</a>'
                if self.server.library is not None:
                    nav += '<a href="/library">Library · 书架</a>'
                raw = (
                    path.read_text()
                    .replace('<button id="language"', nav + '<button id="language"', 1)
                    .encode()
                )
            elif url == "/library":
                raw = (
                    path.read_text()
                    .replace('class="here" href="/"', 'class="here" href="/library"')
                    .replace(
                        '<a href="/desk"',
                        '<a href="/">Chat · 对话</a><a href="/desk"',
                        1,
                    )
                ).encode()
            else:
                raw = path.read_bytes()
            return self.send(raw, kind=kind + "; charset=utf-8")
        return super().do_GET()


class Workspace:
    """At most one active conversation. A replaced tab cannot enter the next one."""

    def __init__(
        self,
        net,
        library=None,
        plates=None,
        fields=None,
        uploaded=None,
        composed=None,
        navigator=None,
        highlighter=None,
        notices=None,
        passage=None,
        till=None,
        study=None,
    ):
        self.study = study
        self.till = till
        self.composed = composed
        self.navigator = navigator
        self.highlighter = highlighter
        self.notices = notices
        self.passage = passage
        self.net = net
        self.library = library
        self.plates = plates
        self.fields = fields
        self.uploaded = uploaded
        self.illustrated = None
        if (
            plates is not None
            and net.writer is not None
            and getattr(getattr(library, "books", None), "encoder", None) is not None
        ):
            from .pictured_history import Illustrated

            self.illustrated = Illustrated(net, plates, library.books)
        self.short = (
            {"text": True, "picture": False, "project": True, "support": False}
            if net.writer is not None
            else None
        )
        self.suggesting = None
        self.talk = conversation.Conversation(net) if net.writer is not None else None
        self.clear()

    def clear(self, *, retain_pdf=False):
        if not retain_pdf and self.uploaded is not None:
            self.uploaded.clear()
        self.until = 0.0
        self.address = None
        self.source = None
        self.ticket = None
        self.studying = False
        if self.study is not None:
            self.study.reset()
        if self.talk is not None:
            self.talk.reset()

    def expunge(self):
        if self.uploaded is not None:
            self.uploaded.expire()
        if self.until and monotonic() >= self.until:
            self.clear()

    def features(self):
        books = []
        if self.library is not None:
            books = [
                dict(name=k, count=len(v.identities))
                for k, v in self.library.volumes.items()
            ]
        from . import candidate_pages

        return dict(
            about=self.net.about,
            compare_pages=candidate_pages.supported(self.net, self.library),
            ttl=TTL,
            search_pdf=self.uploaded is not None,
            spread=self.net.about.get("only") != "receipt",
            books=books,
            semantic=bool(
                self.library
                and hasattr(getattr(self.library, "books", None), "encoder")
            ),
            fields=self.fields.details() if self.fields else [],
            short=self.short,
            compose=self.composed is not None,
            navigate=self.navigator is not None,
            highlight=self.highlighter is not None,
            camera=getattr(self.highlighter, "camera", None),
            quote=self.notices is not None,
            passage=self.passage is not None,
            receipt=self.till is not None,
            study=self.study.language if self.study is not None else None,
            line_camera=getattr(self.study, "lines", None) is not None,
            screen=self.notices is not None and self.notices.checker is not None,
            inquiry=list(self.illustrated.view.names) if self.illustrated else [],
            plates=self.plates is not None,
            editions=list(self.plates.details.values()) if self.plates else [],
            history=self.plates.decision if self.plates else None,
            bytes_page=pages.MAX_FILE,
            bytes_pdf=library.PDF_MAX,
        )

    def _choose(self, question, page, selection):
        """Read a complete PDF once, passing only a selected raster to the writer."""
        if isinstance(selection, dict) and set(selection) == {"reference"}:
            if page is not None:
                raise ValueError("Choose the original sheet or a new document")
            from .citation import reopen

            return reopen(selection["reference"], self.plates, self.fields)
        if isinstance(selection, dict) and "spread" in selection:
            from . import spread_index

            return spread_index.choose(
                self.net, self.library, self.uploaded, question, page, selection
            )
        if not isinstance(selection, dict) or selection.keys() - {"book", "page"}:
            raise ValueError("Unexpected scope")
        number = selection.get("page")
        if number is not None:
            books.valid_page(number)
        scope = selection.get("book")
        if "book" in selection:
            if self.library is None or page is not None:
                raise ValueError("Choose a book or supply the document directly")
            if scope is not None and (
                not isinstance(scope, str) or scope not in self.library.volumes
            ):
                raise ValueError("Unknown volume")
            if number is not None and scope is None:
                raise ValueError("A page number needs a specific volume")
            if number is None:
                items = self.library.search(question, scope)
                head = items["results"][0]
                scope, number = head["book"], head["page"]
            else:
                items = None
            if items is not None:
                semantic = hasattr(getattr(self.library, "books", None), "encoder")
                items["method"] = (
                    ("joint_typed" if isinstance(question, str) else "picture")
                    if semantic
                    else "optical"
                )
            volume = self.library.volumes[scope]
        elif library.is_volume(page):
            if isinstance(page, bytes):
                if number is not None:
                    from .open_pdf import numbered

                    return numbered(page, number)
                if self.uploaded is not None:
                    return self.uploaded.choose(self.net.eye, page, question)
            volume = self.net.page(page)
            if number is None:
                info, first = volume.select(self.net.eye, question)
                number = info["selected"]
                items = dict(
                    ties=info["ties"],
                    results=[
                        dict(page=n, score=info["scores"][n - 1])
                        for n in info["order"][:12]
                    ],
                )
                if first.key != volume.identities[number - 1]:
                    raise ArithmeticError("Selected page does not match source")
            else:
                items = None
        elif number is not None:
            raise ValueError("A page number requires multiple pages")
        else:
            return page, None
        if not 1 <= number <= len(volume.identities):
            raise ValueError("Page out of range")
        doc = volume.page(number - 1)
        digest = volume.identities[number - 1]
        if doc.key != digest or pages.identity(doc.picture) != digest:
            raise ArithmeticError("Page changed during selection")
        if scope is not None:
            pdf = volume.directory["source_sha256"]
        elif isinstance(page, bytes):
            pdf = pages.sha(page)
        else:
            pdf = None
        return doc.picture, dict(
            book=scope,
            number=number,
            count=len(volume.identities),
            pdf=pdf,
            rgb=digest,
            rank=items,
        )

    def _issue(self, out, stamp, started):
        if stamp:
            self.ticket = token_hex(32)
            self.until = monotonic() + TTL
        else:
            self.clear()
        return dict(
            **desk.encode(out),
            continuation=self.ticket,
            ttl=TTL,
            seconds=monotonic() - started,
        )

    def follow(self, question, ticket):
        started = monotonic()
        self.expunge()
        if (
            not isinstance(ticket, str)
            or len(ticket) != 64
            or not ticket.isascii()
            or self.ticket is None
            or not compare_digest(self.ticket, ticket)
        ):
            return dict(error="expired")
        # Rotate after success. A request that fails never authorizes another client.
        previous = self.ticket
        try:
            if self.studying:
                out = self.study.ask(question)
                return self._issue(out, out.record["ready"], started)
            out = placed.read(self.talk, self.net.writer, question, follow=True)
            self.source = anchors.attach(self.net.eye, out, self.source)
            out.record["citation"] = self.address
            return self._issue(out, self.talk.ready, started)
        except ValueError as error:
            if "conversation is full" in str(error):
                self.clear()
                return dict(error="full")
            raise
        finally:
            if self.ticket == previous:
                self.clear()

    def amounts(self, source):
        started = monotonic()
        self.clear()
        if self.till is None:
            raise ValueError("Open a receipt reader before requesting amounts")
        return self._issue(self.till(source), False, started)

    def fresh(self, question, *, page=None, selection=None, mode="discuss"):
        started = monotonic()
        self.clear(
            retain_pdf=bool(
                isinstance(page, bytes)
                and library.is_volume(page)
                and not (
                    isinstance(selection, dict)
                    and (
                        "page" in selection
                        or isinstance(selection.get("spread"), (list, tuple))
                    )
                )
            )
        )
        if mode == "short":
            if not self.short or page is not None or selection not in (None, {}):
                raise ValueError("Ask just one question without a document")
            from .brief_answer import Question

            source = placed.image(question)
            photo = isinstance(source, bytes) and not source.startswith(desk.MAGIC)
            if not self.short["picture" if photo else "text"]:
                raise ValueError("This input needs visual chat")
            use = self.short["support" if photo else "project"]
            if use and photo and self.suggesting is None:
                from equisymbol.turn_reader import Reader

                self.suggesting = Reader.load(
                    sha256="976d3b74bf5a4c0117d464266b2b9150a581e7f08bfcef2b08a20b96bcdd8b0e",
                    device="cpu",
                    graphs=False,
                )
            result = Question(self.net, self.suggesting).ask(
                source, symbols=use, limit=192
            )
            return self._issue(result, False, started)
        if mode in ("entry", "date"):
            if self.fields is None or page is not None:
                raise ValueError("This reading uses the original dictionary")
            if (
                not isinstance(selection, dict)
                or "edition" not in selection
                or selection.keys() - {"edition", "suggest"}
                or not isinstance(selection.get("suggest", False), bool)
            ):
                raise ValueError("Choose one dictionary")
            out = self.fields(placed.image(question), task=mode, **selection)
            return self._issue(out, False, started)
        if mode == "study":
            lines = selection == {"camera": "lines"}
            if (
                self.study is None
                or page is None
                or (not lines and selection not in (None, {}))
            ):
                raise ValueError("Supply one supported passage or photograph")
            try:
                out = (
                    self.study.ask(question, page, lines=True)
                    if lines
                    else self.study.ask(question, page)
                )
                self.studying = True
                return self._issue(out, out.record["ready"], started)
            except Exception:
                self.clear()
                raise
        if mode == "passage":
            if self.passage is None or page is None or selection not in (None, {}):
                raise ValueError("Give a passage and a question to an enabled reader")
            return self._issue(self.passage(page, question), False, started)
        if mode in ("quote", "screen"):
            if self.notices is None or page is None or selection not in (None, {}):
                raise ValueError("Provide a short passage and a question")
            return self._issue(self.notices(page, question, mode=mode), False, started)
        if mode == "highlight":
            if self.highlighter is None or page is None or selection not in (None, {}):
                raise ValueError("Choose a short passage and ask a question about it")
            return self._issue(self.highlighter(page, question), False, started)
        if mode == "navigate":
            if self.navigator is None or page is None or selection not in (None, {}):
                raise ValueError("Provide a question and a passage for visual search")
            return self._issue(self.navigator(page, question), False, started)
        if mode == "compose":
            if self.composed is None or page is None or selection not in (None, {}):
                raise ValueError(
                    "Use the native writer with a short passage and a question"
                )
            return self._issue(self.composed(page, question), False, started)
        if mode == "inquiry":
            if (
                self.illustrated is None
                or page is not None
                or not isinstance(selection, dict)
                or set(selection) != {"edition"}
            ):
                raise ValueError("Choose one local history volume for the question")
            out = self.illustrated(placed.image(question), selection["edition"])
            return self._issue(out, False, started)
        if mode == "plates":
            if self.plates is None or page is not None:
                raise ValueError("Use a single question for historical forms")
            if selection is None:
                selection = {}
            if not isinstance(selection, dict) or selection.keys() - {"edition"}:
                raise ValueError("Select one edition or both")
            return self._issue(
                self.plates(placed.image(question), selection.get("edition")),
                False,
                started,
            )
        if mode == "screenshot" and "screenshot" not in self.net.about.get("modes", ()):
            raise ValueError("Open the reader with --screenshot to use this mode")
        if mode not in (
            "auto",
            "discuss",
            "extract",
            "illustrate",
            "wide",
            "guided",
            "screenshot",
        ):
            raise ValueError("Unknown conversation mode")
        comparing = isinstance(selection, dict) and "compare" in selection
        if comparing:
            from . import candidate_pages

            if (
                mode != "wide"
                or set(selection) != {"book", "compare"}
                or selection["compare"] is not True
                or page is not None
            ):
                raise ValueError("Compare pages in one book in whole-page reading mode")
            original, address = candidate_pages.choose(
                self.net, self.library, placed.image(question), selection["book"]
            )
        else:
            original, address = self._choose(
                placed.image(question), page, {} if selection is None else selection
            )
        if mode in ("extract", "wide", "guided", "screenshot"):
            if original is None:
                raise ValueError("Choose a page")
            if mode != "extract" and self.net.writer is None:
                raise ValueError("Page writing needs the companion")
            out = self.net.ask(
                placed.image(question), page=placed.image(original), mode=mode
            )
            if (
                address is not None
                and out.record["evidence"]["source"]["rgb"] != address["rgb"]
            ):
                raise ArithmeticError("Page differs from citation")
            if mode != "extract":
                written = out.record["written"][mode]
                if written["question"] != out.record["evidence"]["question"]["rgb"]:
                    raise ArithmeticError("Question changed while writing")
                if (
                    mode == "wide"
                    and written["view"] != out.record["evidence"]["source"]["rgb"]
                ):
                    raise ArithmeticError("Writer saw another page")
            if (
                comparing
                and address["rank"]["query"]
                != out.record["evidence"]["question"]["rgb"]
            ):
                raise ArithmeticError("Writer saw a different question")
            out.record["citation"] = address
            return self._issue(out, False, started)
        if self.talk is None:
            raise ValueError("This workspace has no companion writer")
        routing = None
        visual = question
        if mode == "auto" and original is None and self.net.shelf:
            from equisymbol.language import _choice

            engine = self.net.writer
            visual = engine.see(session.one(question))
            routing, signal = _choice(engine._writers.app, visual.read())
            mode = "illustrate" if routing["action"] == "illustrate" else "discuss"
        if mode == "illustrate":
            if original is not None or not self.net.shelf:
                raise ValueError("The dictionary takes the question alone")
            out = self.net.ask(placed.image(question), mode="illustrate")
            keep = False
        else:
            try:
                out = placed.read(self.talk, self.net.writer, visual, page=original)
            except Exception:
                self.clear()
                raise
            if address is not None and out.record["page"]["rgb"] != address["rgb"]:
                self.clear()
                raise ArithmeticError("Reply did not use the selected raster")
            try:
                self.source = anchors.attach(self.net.eye, out)
            except Exception:
                self.clear()
                raise
            self.address = address
            out.record["citation"] = address
            keep = self.talk.ready
        if routing is not None:
            out.record["decision"] = routing
            out.files["action.eqg"] = signal
            out.record["sha256"]["action.eqg"] = pages.sha(signal)
        return self._issue(out, keep, started)


class Application(desk.Application):
    def __init__(self, workspace, port=8269):
        self.workspace = workspace
        self.library = workspace.library
        self.capabilities = workspace.features()
        self.papers = getattr(workspace, "papers", None)
        if self.papers is not None:
            self.capabilities["papers"] = self.papers.features()
        super().__init__(workspace.net, port)
        self.RequestHandlerClass = Route

    def forget(self):
        super().forget()
        self.workspace.clear()
        if self.papers is not None:
            self.papers.clear()

    def service_actions(self):
        super().service_actions()
        due = self.workspace.until and self.workspace.until <= monotonic()
        reading_due = (
            self.papers is not None
            and self.papers.until
            and self.papers.until <= monotonic()
        )
        if (
            due or reading_due or self.workspace.uploaded is not None
        ) and self.lock.acquire(False):
            try:
                self.workspace.expunge()
                if self.papers is not None:
                    self.papers.expire()
            finally:
                self.lock.release()

    def respond(self, obj, *, book=None):
        if not isinstance(obj, dict):
            raise ValueError("Expected request")
        if self.capabilities["about"].get("only") == "receipt" and (
            obj.get("room") != "receipt" or book is not None
        ):
            raise ValueError("This reader takes receipts only")
        if self.capabilities["about"].get("only") == "study" and (
            book is not None
            or not (
                obj.get("room") == "follow"
                or obj.get("room") == "new"
                and obj.get("mode") == "study"
            )
        ):
            raise ValueError("Supply a passage and a question")
        if obj.get("room") == "papers":
            if not self.papers:
                raise ValueError("Article reading is disabled")
            desk.Application.forget(self)
            self.workspace.clear()
            return self.papers.request(obj, book)
        if self.papers is not None:
            self.papers.clear()
        if "library" in obj:
            if self.library is None or book is not None:
                raise ValueError("Library unavailable")
            self.forget()
            return self.library.request(obj)
        if "room" not in obj:
            self.workspace.clear()
            return super().respond(obj, book=book)
        # Switching to conversation mode always releases the independent page cache.
        desk.Application.forget(self)
        if obj["room"] == "receipt":
            if set(obj) != {"room", "page"} or book is not None:
                raise ValueError("Choose one receipt image")
            return self.workspace.amounts(placed.item(obj["page"]))
        question = placed.item(obj["question"])
        if obj["room"] == "follow":
            if book is not None or set(obj) != {"question", "room", "continuation"}:
                raise ValueError("Follow-up cannot change the source")
            return self.workspace.follow(question, obj["continuation"])
        if obj["room"] != "new" or set(obj) - {
            "question",
            "room",
            "page",
            "scope",
            "mode",
        }:
            raise ValueError("Invalid reading request")
        source = (
            book
            if book is not None
            else placed.item(obj["page"])
            if obj.get("page") is not None
            else None
        )
        return self.workspace.fresh(
            question, page=source, selection=obj.get("scope"), mode=obj["mode"]
        )


@contextmanager
def opened(
    *,
    cpu=False,
    dictionary=True,
    items=(),
    index=None,
    plates=None,
    fields=None,
    search_pdf=False,
    screenshot=False,
    composed=None,
    navigator=None,
    highlighter=None,
    notices=None,
    passages=False,
    receipts=False,
    study=None,
):
    pin = manifest()
    if screenshot and cpu:
        raise ValueError("The screenshot update needs the GPU writer")
    if items:
        books.checked(items)
    with session.open_reader(
        writer=not cpu, pin=pin, shelf=bool(dictionary and not cpu)
    ) as model:
        if screenshot:
            from . import screen_release

            model = screen_release.attach(model)
        room = None
        if items:
            collection = books.restore(model, items)
            if index:
                collection = index(
                    zip(collection.names, collection.volumes, strict=True)
                )
            room = books.Collection(model, collection)
        active = fields(room) if fields is not None else None
        uploaded = None
        if search_pdf:
            if cpu:
                raise ValueError(
                    "Picture search in a PDF needs the visual encoder on GPU"
                )
            from . import loan, spread_index

            encoder = getattr(room.books, "encoder", None) if room else None
            uploaded = spread_index.Directory(
                encoder if encoder is not None else loan.Transient(), TTL
            )
        long_reader = None
        if passages:
            from . import passage

            long_reader = passage.Reader.load(
                pin=passage.RELEASE, device="cpu" if cpu else "cuda"
            )
        amounts = None
        if receipts:
            from . import till

            amounts = till.Reader.load("cpu" if cpu else "cuda")
        user = Workspace(
            model,
            room,
            plates,
            active,
            uploaded,
            composed,
            navigator,
            highlighter,
            notices,
            long_reader,
            amounts,
            study,
        )
        try:
            yield user
        finally:
            user.clear()
            if room:
                room.preview.cache_clear()
                room.cover.cache_clear()


def serve(user, port):
    with Application(user, port) as app:
        print(f"Open http://{app.host}/ on this computer. Ctrl+C to close.", flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.forget()


def options(argv=None):
    """Expand workstation profiles into the same independently checked options."""
    p = ArgumentParser(
        description="Read visually. Host a private conversation on this machine."
    )
    p.add_argument(
        "--cpu", action="store_true", help="Native page extraction without a companion"
    )
    p.add_argument(
        "--no-dictionary",
        action="store_true",
        help="Disable optional illustrated dictionary",
    )
    p.add_argument(
        "--papers",
        action="store_true",
        help="Read full English articles as printed lines and search them by question",
    )
    p.add_argument(
        "--motion",
        action="store_true",
        help="With --study-only, follow questions about one English story using two image inputs on a GPU.",
    )
    p.add_argument(
        "--study-only",
        action="store_true",
        help="Read English screenshots and short passages with one native GPU reader. Add --cpu to run on a CPU.",
    )
    p.add_argument("--port", type=int, default=8269)
    p.add_argument(
        "--all",
        action="store_true",
        help="Open the installed workspace with the selected follow-up model, "
        "whole-passage reader, camera, supporting marks and receipts. "
        "Use --cpu to run the native readers alone.",
    )
    p.add_argument(
        "--workspace",
        action="store_true",
        help=(
            "Enable the native passage tools. On GPU also open the installed books, "
            "illustrated histories, printed dictionaries, screenshot reader and PDF search. "
            "Use --pdf to substitute a custom library."
        ),
    )
    p.add_argument(
        "--receipts",
        action="store_true",
        help="Read five money fields on a photograph, preserving the source and glyphs",
    )
    p.add_argument(
        "--study",
        choices=(
            "english",
            "cited",
            "printed",
        ),
        help="Follow a sequence of questions about one page on the native CPU reader",
    )
    p.add_argument(
        "--passages",
        action="store_true",
        help="Read up to 4,096 marks and show the source of a proposed answer (experimental)",
    )
    p.add_argument(
        "--support",
        action="store_true",
        help="Also let the experimental bilingual reader withhold uncertain extracts",
    )
    p.add_argument(
        "--quote",
        action="store_true",
        help="Read an English or Chinese passage visually and quote the source",
    )
    p.add_argument(
        "--camera",
        action="store_true",
        help="Use the trained Crop camera on pictured Chinese quotations (implies --highlight)",
    )
    p.add_argument(
        "--highlight",
        action="store_true",
        help="Copy a short answer in the original glyphs of a Chinese passage (research only)",
    )
    p.add_argument(
        "--navigate",
        action="store_true",
        help="Enable visual search for an exact quotation in Chinese text (research only)",
    )
    p.add_argument(
        "--compose",
        action="store_true",
        help="Enable the native Chinese short-passage writer on CPU (research only)",
    )
    p.add_argument(
        "--screenshot",
        action="store_true",
        help="Enable the local Chinese screenshot adapter (research only)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Check model releases and any configured PDFs without opening the server",
    )
    p.add_argument(
        "--history",
        action="store_true",
        help="Read original glyph columns from the two installed history volumes",
    )
    p.add_argument(
        "--fields",
        action="store_true",
        help="Open the local printed English dictionaries for visual entry lookup",
    )
    p.add_argument(
        "--semantic",
        action="store_true",
        help="Stage a 2B page encoder for library searches on the same GPU as the writer",
    )
    p.add_argument(
        "--search-pdf",
        action="store_true",
        help="Enable experimental 2B picture search in attached PDFs on the writer GPU",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--library", action="store_true", help="Also open the configured private books"
    )
    group.add_argument(
        "--pdf",
        action="append",
        type=Path,
        help="Add a trusted local PDF to the library. Repeat for additional volumes.",
    )
    a = p.parse_args(argv)
    if not 1024 <= a.port <= 65535:
        p.error("Choose an unprivileged port")
    if a.motion and (not a.study_only or a.cpu):
        p.error("Use --motion with --study-only on a GPU")
    if a.study_only:
        if any(
            v
            for k, v in vars(a).items()
            if k not in ("port", "cpu", "check", "study_only", "motion")
        ):
            p.error("Use --study-only with --port, --cpu, --motion or --check")
        return a
    if a.all:
        from equisymbol.follow_page import DEFAULT

        a.workspace = a.passages = a.camera = a.support = a.receipts = a.papers = True
        a.study = a.study or DEFAULT
    if a.support:
        a.quote = True
    if a.camera:
        a.highlight = True
    if a.workspace:
        from . import till

        a.receipts = a.receipts or till.available()
        a.compose = a.navigate = a.highlight = a.quote = True
        if not a.cpu:
            a.search_pdf = a.screenshot = a.semantic = True
            if not a.pdf:
                a.library = a.history = a.fields = True
    if a.cpu and (a.screenshot or a.search_pdf or a.semantic):
        p.error("Screenshot writing, semantic search and PDF search need a GPU writer")
    if a.semantic and not (a.library or a.pdf):
        p.error("--semantic requires --pdf or --library")
    return a


def main():
    a = options()
    os.umask(0o077)
    if a.study_only:
        from . import standalone

        return standalone.main(a, serve)
    study = None
    if a.study:
        from .question_series import Native

        study = Native.open(a.study)
        if a.all and a.study == "cited":
            study.enable_lines()
        print("Verified native follow-up model.", a.study, flush=True)
    composed = None
    if a.compose:
        from . import shape_reply

        composed = shape_reply.open_writer()
        print("Verified native glyph writer and visual source replay.", flush=True)
    navigator = None
    if a.navigate:
        from . import passage_quote

        navigator = passage_quote.open_search(composed)
        print("Verified visual search and quotation reader.", flush=True)
    highlighter = None
    if a.highlight:
        from . import highlight

        highlighter = highlight.restore(composed, navigator)
        if a.camera:
            from . import crop

            highlighter = crop.Reader(highlighter)
            print("Verified Crop camera for pictured Chinese quotations.", flush=True)
        print("Opened native visual passage reader.", flush=True)
    notices = None
    if a.quote:
        from . import notice

        notices = notice.Reader.load(pin=notice.RELEASE if a.support else None)
        print("Verified English and Chinese passage reader.", flush=True)
    if a.screenshot:
        if a.check:
            from . import screen_release

            screen_release.checked(manifest())
            print("Verified screenshot reader and attachment test.")
    items = books.sources(a.pdf) if a.pdf or a.library else ()
    index = None
    if items:
        from . import postings

        postings.verify_release()
        index = postings.Books
    if a.search_pdf:
        if a.check and not a.semantic:
            from . import loan

            loan.checkpoint()
    if a.semantic:
        from . import loan

        if a.check:
            loan.checkpoint()
        index = loan.Books
    plates = None
    if a.history or a.library:
        from . import book_plates, history_release

        if a.history or (
            not history_release.PREVIEW
            and (book_plates.PRIVATE / "index.json.gz").is_file()
        ):
            plates = book_plates.Desk.load(
                history_release.RECOUNT,
                items=items if a.library else None,
                preview=history_release.PREVIEW,
            )
            print("Opened two history books", plates.decision["model"], flush=True)
    field_loader = None
    if a.fields or a.library:
        from . import field_station, field_release, field_policy

        if a.fields or (
            field_release.RECOUNT
            and all(
                (field_station.PRIVATE / (k + ".eqfields")).is_file()
                for k in field_station.BOOKS
            )
        ):

            def load_fields(room):
                station = field_station.Desk.load(
                    field_release.RECOUNT,
                    items=items if a.library else None,
                    collection=room if a.library else None,
                )
                if not station.details():
                    raise ValueError("No qualified field task available")
                print(
                    "Opened printed fields for",
                    len(station.details()),
                    "books",
                    flush=True,
                )
                return field_policy.Desk(station)

            field_loader = load_fields
    if a.check:
        if a.receipts:
            from . import till

            till.Reader.load()
            print("Verified native receipt weights.", flush=True)
        if field_loader:
            field_loader(None)
        if a.passages:
            from . import passage

            passage.Reader.load(pin=passage.RELEASE)
        if a.papers:
            from .. import paper_search

            paper_search.Engine.load(
                shared=study.reader
                if study is not None and study.language == "cited"
                else None
            )
            print("Verified printed article reader.", flush=True)
        runtime.load_spec(runtime.HOME, manifest())
        for name, _ in PUBLIC.values():
            if not Path(__file__).with_name(name).is_file():
                raise FileNotFoundError(name)
        print(
            f"Verified native model, interface and {books.checked(items) if items else 0:,} local pages."
        )
        return
    with opened(
        cpu=a.cpu,
        dictionary=not a.no_dictionary,
        items=items,
        index=index,
        plates=plates,
        fields=field_loader,
        search_pdf=a.search_pdf,
        screenshot=a.screenshot,
        composed=composed,
        navigator=navigator,
        highlighter=highlighter,
        notices=notices,
        passages=a.passages,
        receipts=a.receipts,
        study=study,
    ) as user:
        if a.papers:
            from .page_search import Station

            user.papers = Station.open(user, allow_writer=True)
            print(
                "Printed papers available at http://127.0.0.1:%d/papers" % a.port,
                flush=True,
            )
        try:
            serve(user, a.port)
        finally:
            if a.papers:
                user.papers.clear()


if __name__ == "__main__":
    main()
