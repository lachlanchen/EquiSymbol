"""Pass a digital book to the same image and glyph boundary as a scan.

No script, font, resource fetch, implied reading or picture resizing. A block
points to the literal text and primary inline rasters in document order.
Alternative text and provenance never enter the model. Whitespace is folded
between runs as in the source book panels. No CSS layout is inferred here.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import posixpath
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile, BadZipFile, ZIP_STORED, ZIP_DEFLATED

from lxml import etree
from PIL import Image

from .stream_folio import Folio, Glyph, size_ok
from .stream_codec import LIMIT

MIB = 1 << 20
CONTAINER = "META-INF/container.xml"
BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6"}
IGNORE = {"script", "style", "template", "head"}
OTHER = {"object", "svg", "math", "audio", "video", "iframe", "canvas", "image", "embed"}
MAX_CELLS = min(16368, LIMIT)
MAX_AREA = 16_000_000
IMAGE_TYPES = ("PNG", "JPEG", "GIF", "WEBP", "BMP")


class SourceError(ValueError):
    """Reading this block in full requires a resource we cannot supply."""


def digest(blob):
    return sha256(blob).hexdigest()


def _legal(s):
    return (
        isinstance(s, str) and 0 < len(s) <= 2048 and not any(ord(c) < 32 or c in "\\:\x7f" for c in s)
    )


def safe(s):
    if not _legal(s) or any(c in ("", ".", "..") for c in s.split("/")):
        raise SourceError("Expected a distinct local file name")
    return s


def resolve(base, href):
    """Resolve a URI against the book root without giving it filesystem access."""
    if not _legal(href) or href.startswith(("/", " ")):
        raise SourceError("Inline reference must be local")
    u = urlsplit(href)
    if u.scheme or u.netloc or u.query or not u.path:
        raise SourceError("Unexpected resource")
    path = unquote(u.path, encoding="utf-8", errors="strict")
    if not _legal(path) or path.startswith("/"):
        raise SourceError("Unsupported file path")
    return safe(posixpath.normpath(posixpath.join(posixpath.dirname(base), path)))


def _name(node):
    return etree.QName(node.tag).localname.lower() if isinstance(node.tag, str) else None


def xml(raw):
    if not raw or len(raw) > 12 * MIB or b"\0" in raw or b"<!ENTITY" in raw.upper():
        raise SourceError("Unsupported XML size or entity")
    try:
        doc = etree.fromstring(
            raw,
            etree.XMLParser(
                resolve_entities=False,
                load_dtd=False,
                recover=False,
                no_network=True,
                huge_tree=False,
                collect_ids=False,
            ),
        )
    except etree.XMLSyntaxError as exc:
        raise SourceError("Unreadable XML") from exc
    if any(isinstance(x, etree._Entity) for x in doc.iter()):
        raise SourceError("Unresolved entity")
    return doc


@dataclass(frozen=True)
class Entry:
    chapter: int
    member: str
    block: int
    paragraph: int | None
    kind: str
    text: str
    sources: tuple[str, ...]
    issue: str | None = None

    @property
    def locator(self):
        return f"{self.member}#block-{self.block}"


@dataclass(frozen=True)
class Picture:
    index: int
    file: str
    sha256: str
    glyph: str


@dataclass(frozen=True)
class Paragraph:
    entry: Entry
    surface: Folio
    pictures: tuple[Picture, ...]

    def tape(self, joint):
        data = joint.encode(self.surface)
        if joint.read(data).cells.strip_labels() != self.surface.strip_labels():
            raise RuntimeError("Book changed at model boundary")
        return data


def _content(node, member):
    """Consume text, descendants, then tails. Never flatten attributes."""

    def visit(n):
        if n.text:
            yield n.text
        for sub in n:
            name = _name(sub)
            if name == "img":
                yield (resolve(member, sub.get("src")),)
            elif name == "br":
                yield " "
            elif name in OTHER or name in BLOCKS:
                raise SourceError("Unsupported embedded media or nested paragraphs")
            elif name and name not in IGNORE:
                yield from visit(sub)
            if sub.tail:
                yield sub.tail

    pieces = []
    src = []
    for part in visit(node):
        if isinstance(part, tuple):
            pieces.append("\ufffc")
            src.append(part[0])
        else:
            if "\ufffc" in part:
                raise SourceError("Ambiguous literal object character")
            pieces.append(part)
    s = re.sub(r"\s+", " ", "".join(pieces)).strip()
    if len(s) > MAX_CELLS:
        raise SourceError("Split a long paragraph")
    return s, tuple(src)


def _index(doc, chapter, member):
    paragraph = -1
    block = -1
    for element in doc.iter():
        name = _name(element)
        if name not in BLOCKS or any(_name(x) in IGNORE for x in element.iterancestors()):
            continue
        block += 1
        paragraph += int(name == "p")
        issue = None
        try:
            s, urls = _content(element, member)
        except SourceError as e:
            s, urls, issue = "", (), str(e)
        yield Entry(chapter, member, block, paragraph if name == "p" else None, name, s, urls, issue)


def _raster(raw, remaining):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16 * MIB:
        raise SourceError("Picture missing or too large")
    try:
        with Image.open(BytesIO(raw), formats=IMAGE_TYPES) as image:
            if (
                not size_ok(*image.size)
                or image.width * image.height > remaining
                or getattr(image, "is_animated", False)
            ):
                raise SourceError("Unsupported animation or image area")
            return Glyph.from_image(image, method="book")
    except (OSError, Image.DecompressionBombError) as exc:
        raise SourceError("Unreadable inline image") from exc


class Book:
    """Offline, read-only book. One opened volume can serve many model queries."""

    def __init__(self, items, fetch):
        self.entries = tuple(items)
        self._fetch = fetch

    @classmethod
    def html(cls, raw, resources, *, encoding="utf-8"):
        """resources is a caller-supplied map of relative path to bytes."""
        if (
            not isinstance(raw, bytes)
            or not 0 < len(raw) <= 12 * MIB
            or encoding not in ("utf-8", "latin-1")
        ):
            raise SourceError("Unexpected HTML")
        body = raw.decode(encoding).encode("utf-8")
        parser = etree.HTMLParser(
            encoding="utf-8", no_network=True, recover=True, huge_tree=False, collect_ids=False
        )
        doc = etree.fromstring(body, parser)
        if doc is None:
            raise SourceError("Empty HTML")
        return cls(_index(doc, 0, "book.html"), dict(resources).__getitem__)

    @classmethod
    def epub(cls, raw):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= 64 * MIB:
            raise SourceError("Unexpected EPUB size")
        try:
            z = ZipFile(BytesIO(raw))
            if len(z.infolist()) > 20000 or sum(v.file_size for v in z.infolist()) > 256 * MIB:
                raise SourceError("Too many or too large entries")
            members = {}
            for v in z.infolist():
                name = safe(v.filename.removesuffix("/"))
                if (
                    name in members
                    or v.orig_filename != v.filename
                    or v.flag_bits & 1
                    or v.file_size > 32 * MIB
                    or v.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                    or (v.external_attr >> 28) == 10
                ):
                    raise SourceError("Unsafe book member")
                members[name] = v
            total = 0

            def fetch(name):
                if name not in members or members[name].is_dir():
                    raise SourceError("Missing book member")
                try:
                    return z.read(members[name])
                except (BadZipFile, OSError) as exc:
                    raise SourceError("Damaged book member") from exc

            def section(name):
                nonlocal total
                total += members[name].file_size
                if total > 48 * MIB:
                    raise SourceError("Book text exceeds the inspection budget")
                return xml(fetch(name))

            root = section(CONTAINER)
            bookfile = next(x.get("full-path") for x in root.iter() if _name(x) == "rootfile")
            package = safe(bookfile)
            opf = section(package)
            manifest = {}
            for x in opf.iter():
                if _name(x) == "item":
                    ident = x.get("id")
                    if not ident or ident in manifest:
                        raise SourceError("Invalid spine manifest")
                    manifest[ident] = x.get("href")
            chain = [
                resolve(package, manifest[x.get("idref")]) for x in opf.iter() if _name(x) == "itemref"
            ]
            if not chain or len(chain) > 4096:
                raise SourceError("Unexpected reading order")
            entries = []
            for ic, member in enumerate(chain):
                entries.extend(_index(section(member), ic, member))
                if len(entries) > 150000:
                    raise SourceError("Too many paragraphs")
            return cls(entries, fetch)
        except (KeyError, BadZipFile, OSError, StopIteration) as exc:
            raise SourceError("Damaged EPUB or invalid reading order") from exc

    def at(self, i, tiles):
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(self.entries):
            raise IndexError("No such paragraph")
        block = self.entries[i]
        if block.issue:
            raise SourceError(block.issue)
        parts = block.text.split("\ufffc")
        cells = []
        pictures = []
        budget = MAX_AREA - 1024 * (len(block.text) - len(block.sources))
        if budget < 0:
            raise SourceError("Paragraph too large")
        byte_limit = 64 * MIB
        for index, run in enumerate(parts):
            if run:
                cells.extend(Folio.typed(run, tiles).cells)
            if index >= len(block.sources):
                continue
            name = block.sources[index]
            try:
                raw = self._fetch(name)
            except KeyError as exc:
                raise SourceError("Missing image in provided resources") from exc
            if not isinstance(raw, bytes) or len(raw) > byte_limit:
                raise SourceError("Paragraph has too many image bytes")
            byte_limit -= len(raw)
            glyph = _raster(raw, budget)
            budget -= glyph.width * glyph.height
            pictures.append(Picture(len(cells), name, digest(raw), glyph.digest))
            cells.append(glyph)
        f = Folio(tuple(cells))
        if f.project() != block.text or len(pictures) != len(block.sources):
            raise RuntimeError("Book position lost")
        return Paragraph(block, f, tuple(pictures))
