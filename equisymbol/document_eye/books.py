"""A single local session across trusted PDF collections and the reading desk.

Only the person starting the server can nominate local books. The browser
can request their displayed names and page numbers, never a filesystem path.
"""

from __future__ import annotations

from argparse import ArgumentParser
from base64 import b64encode
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from json import loads
from pathlib import Path
from time import perf_counter
import os

from PIL import Image, ImageOps

from . import desk, library, pages, runtime, session, shelf


RELEASE = library.ROOT / "evidence/stream-v1/reading-library/books.json"
HOME = library.SHELF.parent
COLLECTION = HOME / "personal.json"
MAX_PAGES = 16384
READ = ("wide", "guided", "extract", "compare", "whole")


@dataclass(frozen=True)
class Source:
    name: str
    pdf: Path
    cache: Path
    original: str
    index: str | None = None

    def validate(self):
        if not self.name.strip() or len(self.name) > 255:
            raise ValueError("Invalid book title")
        if (
            self.pdf.is_symlink()
            or not self.pdf.is_file()
            or self.pdf.suffix.casefold() != ".pdf"
            or self.pdf.stat().st_size > library.PDF_MAX
        ):
            raise ValueError(f"Missing, invalid or oversized PDF for {self.name}")
        if checksum(self.pdf) != self.original:
            raise ValueError(f"The source of {self.name} changed")
        if self.cache.is_symlink() or (
            self.index
            and (not self.cache.is_file() or checksum(self.cache) != self.index)
        ):
            raise ValueError(f"The optical directory for {self.name} changed")


def checksum(path):
    h = sha256()
    with path.open("rb") as raw:
        for buf in iter(lambda: raw.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def personal(config=COLLECTION):
    if (
        config.is_symlink()
        or config.stat().st_mode & 0o077
        or config.stat().st_uid != os.getuid()
    ):
        raise PermissionError("The book list must be private")
    info = loads(config.read_bytes())
    if (
        info.get("format") != "EquiSymbol/Books/1"
        or checksum(RELEASE) != info["release"]
    ):
        raise ValueError("Wrong book release")
    metadata = loads(RELEASE.read_bytes())
    items = []
    for k, name, path in info["sources"]:
        entry = metadata["volumes"][k]
        items.append(
            Source(
                name,
                Path(path),
                HOME / (k + ".eqbook"),
                entry["source"],
                metadata["files"][k + ".eqbook"],
            )
        )
    if len(items) != len(metadata["volumes"]):
        raise ValueError("Incomplete book list")
    return items


def sources(paths):
    if not paths:
        return personal()
    known = {}
    if RELEASE.is_file():
        info = loads(RELEASE.read_bytes())
        for k, row in info["volumes"].items():
            cache = HOME / (k + ".eqbook")
            if cache.exists():
                known[row["source"]] = cache, info["files"][cache.name]
    items = []
    for pdf in paths:
        if (
            pdf.is_symlink()
            or not pdf.is_file()
            or pdf.suffix.casefold() != ".pdf"
            or pdf.stat().st_size > library.PDF_MAX
        ):
            raise ValueError("Expected an ordinary local PDF of up to 256 MiB")
        key = checksum(pdf)
        cache, pin = known.get(key, (HOME / "user" / (key + ".eqbook"), None))
        items.append(Source(pdf.stem, pdf, cache, key, pin))
    return items


def checked(items):
    if not 1 <= len(items) <= 48:
        raise ValueError("Use 1 to 48 local books")
    if len({x.name for x in items}) != len(items) or len(
        {x.original for x in items}
    ) != len(items):
        raise ValueError("Use distinct PDFs with different names")
    n = 0
    for source in items:
        source.validate()
        with library.pdf(library.source(source.pdf)) as doc:
            n += len(doc)
        if n > MAX_PAGES:
            raise ValueError("Split libraries larger than 16,384 pages")
    return n


def restore(net, items):
    units = []
    for i, item in enumerate(items):
        tic = perf_counter()
        item.cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if item.cache.parent.is_symlink() or item.cache.parent.stat().st_mode & 0o077:
            raise PermissionError("Use a private optical directory")
        volume = net.page(item.pdf, cache=item.cache)
        if volume.directory["source_sha256"] != item.original:
            raise ValueError("Book changed while opening")
        units.append((item.name, volume))
        status = "reopened" if volume.directory["restored"] else "indexed"
        print(
            f"Book {i+1} of {len(items)}, {len(volume.identities)} pages {status} in {perf_counter()-tic:.2f} s",
            flush=True,
        )
    return shelf.Shelf(units)


def load_pixel(volume, page):
    if (
        not isinstance(page, int)
        or isinstance(page, bool)
        or not 1 <= page <= len(volume.identities)
    ):
        raise ValueError("Unknown page")
    pic = library.reopen(volume.data, page - 1)
    if pages.identity(pic) != volume.identities[page - 1]:
        raise ArithmeticError("Source changed")
    return pic


def raster(pic, size=None):
    data = BytesIO()
    if size:
        pic = ImageOps.contain(pic, size, Image.Resampling.LANCZOS)
        pic.save(data, "JPEG", quality=86, subsampling=0)
    else:
        pic.save(data, "PNG", compress_level=3)
    return b64encode(data.getvalue()).decode("ascii")


def valid_page(value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("Expected a one-based page number")
    return value


class Collection:
    def __init__(self, net, books):
        self.net = net
        self.books = books
        self.volumes = dict(zip(books.names, books.volumes, strict=True))
        # Keep only small covers and a few recent page previews. No questions or answers.
        self.cover = lru_cache(maxsize=48)(self._cover)
        self.preview = lru_cache(maxsize=4)(self._preview)

    def _cover(self, k):
        pic = load_pixel(self.volumes[k], 1)
        return raster(pic, (270, 350))

    def _preview(self, k, j):
        volume = self.volumes[k]
        pic = load_pixel(volume, j)
        return dict(
            name=k,
            page=j,
            pages=len(volume.identities),
            width=pic.width,
            height=pic.height,
            source=volume.identities[j - 1],
            png=raster(pic),
        )

    def contents(self):
        return dict(
            volumes=[
                dict(name=k, pages=len(b.identities), cover=self.cover(k))
                for k, b in self.volumes.items()
            ],
            pages=int(self.books.directory.ends[-1]),
            reader=self.net.about,
            bytes=self.books.directory.nbytes,
            method=self.books.volumes[0].method,
        )

    def search(self, question, book):
        data = self.books.search(self.net.eye, question, book=book)
        return dict(
            query=data.question,
            results=[data.entry(j) for j in range(min(12, len(data.order)))],
            elapsed=data.seconds,
            pages=len(data.order),
            matches=data.work["matches"],
            ties=int((data.scores == data.scores.max()).sum()),
        )

    def read(self, question, book, page, mode):
        if (
            mode not in (*READ, *getattr(self.net, "document_modes", ()))
            or mode not in self.net.modes
        ):
            raise ValueError("Unknown reading mode")
        volume = self.volumes[book]
        if not 1 <= valid_page(page) <= len(volume.identities):
            raise ValueError("Unknown page")
        t = perf_counter()
        opened = volume.page(page - 1)
        answer = self.net.ask(question, page=opened, mode=mode)
        if answer.record["evidence"]["source"]["rgb"] != volume.identities[page - 1]:
            raise ArithmeticError("Page changed")
        answer.record["book"] = dict(
            name=book,
            page=page,
            pages=len(volume.identities),
            pdf=volume.directory["source_sha256"],
            rgb=opened.key,
            elapsed=perf_counter() - t,
        )
        return answer

    def request(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected an object")
        kind = request["library"]
        form = set(request) - {"library"}
        if kind == "contents" and not form:
            return self.contents()
        book = request["book"]
        if kind == "image" and form == {"book", "page"}:
            return self.preview(book, valid_page(request["page"]))
        q = desk.part(request["question"])
        if kind == "search" and form == {"question", "book"}:
            return self.search(q, book)
        if kind == "answer" and form == {"book", "question", "mode", "page"}:
            return desk.encode(self.read(q, book, request["page"], request["mode"]))
        raise ValueError("Invalid library request")


class Route(desk.Route):
    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send({}, 403)
        path = self.path.partition("?")[0]
        if path in {"/", "/books.js", "/books.css"}:
            file, mime = {
                "/": ("books.html", "text/html"),
                "/books.js": ("books.js", "text/javascript"),
                "/books.css": ("books.css", "text/css"),
            }[path]
            return self.send(
                Path(__file__).with_name(file).read_bytes(),
                kind=mime + "; charset=utf-8",
            )
        if path == "/desk":
            html = Path(__file__).with_name("desk.html").read_text()
            body = html.replace(
                '<button id="language"',
                '<a href="/">Library · 书架</a><button id="language"',
                1,
            )
            return self.send(body.encode(), kind="text/html; charset=utf-8")
        return super().do_GET()


class App(desk.Application):
    def __init__(self, collection, port):
        super().__init__(collection.net, port)
        self.RequestHandlerClass = Route
        self.library = collection

    def respond(self, obj, *, book=None):
        if isinstance(obj, dict) and "library" in obj and book is None:
            return self.library.request(obj)
        return super().respond(obj, book=book)


def serve(room, port):
    with App(room, port) as server:
        print(
            f"Open http://{server.host}/ on this computer. Ctrl+C to close.", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.forget()
            room.preview.cache_clear()
            room.cover.cache_clear()


def main(*, opener=session.open_reader, extra_modes=()):
    p = ArgumentParser(
        description="Search trusted local PDFs as glyphs, see the original and answer."
    )
    p.add_argument(
        "--pdf",
        action="append",
        type=Path,
        help="Repeat once for each PDF, or omit to use your library",
    )
    p.add_argument(
        "--cpu", action="store_true", help="Run native search and extraction only"
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="Use the validated single-core compiled search on Linux (requires /usr/bin/c++)",
    )
    p.add_argument("--port", type=int, default=8269)
    p.add_argument("--check", action="store_true")
    queries = p.add_mutually_exclusive_group()
    queries.add_argument("--ask")
    queries.add_argument("--ids", type=int, nargs="+")
    queries.add_argument("--image", type=Path)
    p.add_argument("--book", help="Restrict to a book by name")
    p.add_argument("--page", type=int, help="Read a specific page of that book")
    p.add_argument("--mode", choices=(*READ, *extra_modes, "search"))
    p.add_argument("--out", type=Path, help="New output directory for a single read")
    p.add_argument(
        "--reference",
        action="store_true",
        help="Enable the existing illustrated dictionary on the reading desk",
    )
    a = p.parse_args()
    os.umask(0o077)
    if not 1024 <= a.port <= 65535 or (a.cpu and a.reference):
        p.error(
            "Use an unprivileged port. The illustrated dictionary needs the writer."
        )
    items = sources(a.pdf)
    count = checked(items)
    print(f"Verified {count:,} PDF pages in {len(items)} books", flush=True)
    pin = loads(
        (library.ROOT / "evidence/stream-v1/document-eye/package.json").read_bytes()
    )["files"][runtime.NAME]
    if checksum(runtime.HOME / runtime.NAME) != pin:
        raise ValueError("Unexpected document reader")
    if a.fast:
        from . import postings

        details = postings.verify_release()
        print(f"Compiled page merge in {details['seconds']:.2f} s", flush=True)
    if a.check:
        runtime.load_spec(runtime.HOME, pin)
        return
    q = a.ask if a.ask is not None else a.ids if a.ids is not None else a.image
    if (q is not None and a.mode != "search" and (not a.out or a.out.exists())) or (
        q is None and (a.out or a.mode or a.book or a.page is not None)
    ):
        p.error(
            "A single read needs a question and a new --out directory. Search alone needs only a question."
        )
    if a.mode == "search" and (a.out or a.page is not None):
        p.error("Search does not take a page or write files")
    if a.page is not None and not a.book:
        p.error("Give the book name with the page")
    import json

    with opener(pin=pin, writer=not a.cpu, shelf=a.reference) as net:
        volumes = restore(net, items)
        if a.fast:
            volumes = postings.Books(zip(volumes.names, volumes.volumes, strict=True))
        room = Collection(net, volumes)
        if q is None:
            serve(room, a.port)
            return
        found = room.search(q, a.book) if a.page is None else None
        if a.mode == "search":
            print(json.dumps(found, ensure_ascii=False))
            return
        top = found["results"][0] if found else {"page": a.page, "book": a.book}
        reply = room.read(
            q, top["book"], top["page"], a.mode or ("extract" if a.cpu else "wide")
        )
        if found:
            if found["query"] != reply.record["evidence"]["question"]["rgb"]:
                raise ArithmeticError("Different question at reading")
            reply.record["ranking"] = found
        reply.save(a.out)
        print(json.dumps(reply.record["book"], ensure_ascii=False))


if __name__ == "__main__":
    main()
