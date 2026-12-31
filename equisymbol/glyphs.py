"""In-process access to the local visual reader. No browser, server or companion.

All packet positions, including the slice method, are zero-based with an
exclusive end. Pass an answer or its EQG bytes to read those same marks.
"""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .day import workbook
from .immediate import LIMIT, encode
from .page_packets import Carrier, Folio, digest, lexicon, material, runtime


def _file(path):
    if not path.is_file():
        raise ValueError("Expected an ordinary file")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Each file can have at most 16 MiB")
    if path.suffix.lower() == ".txt":
        return raw.decode("utf-8-sig").rstrip("\r\n")
    if path.suffix.lower() == ".json":
        if len(raw) > 150000:
            raise ValueError("Expected a short array of integer IDs")
        item = json.loads(raw)
        if not isinstance(item, list):
            raise ValueError("Expected an array of integer IDs")
        return item
    if path.suffix.lower() == ".eqg" and not raw.startswith(b"eqglyph\x01"):
        raise ValueError("This file has no EQG header")
    return raw


def _input(x):
    if isinstance(x, Path):
        x = _file(x)
    if isinstance(x, str):
        return {"kind": "text", "data": x}
    if isinstance(x, (tuple, list)):
        if not 0 < len(x) <= 8192 or any(
            not isinstance(i, int) or isinstance(i, bool) or not 0 <= i <= 2**31 - 1
            for i in x
        ):
            raise ValueError("Use integer IDs exported by this reader")
        return {"kind": "ids", "data": json.dumps(x)}
    if isinstance(x, Strip):
        x = x.eqg
    if isinstance(x, Folio):
        x = Carrier.make(lexicon(), x.strip_labels()).payload
    if not isinstance(x, bytes):
        raise TypeError("Supply words, a Path, IDs, image bytes or marks")
    if not 0 < len(x) <= LIMIT:
        raise ValueError("Pass a nonempty image or packet within 16 MiB")
    if x.startswith(b"eqglyph\x01") and Carrier.receive(lexicon(), x).corrections:
        raise ValueError("The EQG packet required a correction")
    return {"kind": "pixels", "data": encode(x)}


@dataclass(frozen=True, slots=True)
class Strip:
    """Original EQG and PNG bytes. No reading is guessed for unidentified marks."""

    eqg: bytes
    png: bytes
    ink: Folio
    framed: bytes | None
    boxes: tuple[tuple[int, int, int, int], ...]
    text: str | None
    ids: tuple[int, ...] | None

    def __len__(self):
        return len(self.ink)

    @classmethod
    def _unpack(cls, m, blobs):
        b, p = blobs[m["packet"]], blobs[m["png"]]
        c = Carrier.receive(lexicon(), b)
        if c.corrections or not 0 < len(c.ink) == m["marks"] == len(m["boxes"]):
            raise ArithmeticError("The packet size or coding changed")
        runtime.verify(b, p, m["boxes"], c.ink)
        text = None if c.unidentified else "".join(c.characters)
        ids = None if c.unidentified else list(c.addresses)
        if (
            m["text"] != text
            or m["addresses"] != ids
            or m["unidentified"] != len(c.unidentified)
        ):
            raise ArithmeticError("Labels and returned marks disagree")
        ruler = None
        if m.get("framed"):
            ruler = blobs[m["framed"]]
            if Folio.read(ruler) != c.ink:
                raise ArithmeticError("The framed PNG changed the answer")
        return cls(
            b,
            p,
            c.ink,
            ruler,
            tuple(map(tuple, m["boxes"])),
            text,
            None if ids is None else tuple(ids),
        )

    def select(self, start, stop):
        """Return the exact requested run of cells, including any unknown shapes."""
        part = workbook.cut(
            dict(mode="cut", packet=_input(self), start=start, stop=stop)
        )
        return Strip._unpack(part["strip"], _decode(part["blobs"]))

    def files(self, key):
        if not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError("Expected a simple stream name")
        out = {key + ".png": self.png, key + ".eqg": self.eqg}
        if self.framed is not None:
            out[key + "-framed.png"] = self.framed
        if self.text is not None:
            out[key + ".txt"] = self.text.encode("utf8")
            out[key + ".ids.json"] = _json(self.ids)
        return out


def _json(x):
    return (
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


def _decode(encoded):
    blobs = {h: b64decode(v, validate=True) for h, v in encoded.items()}
    if any(h != digest(data) for h, data in blobs.items()):
        raise ArithmeticError("A returned file failed its digest check")
    return blobs


@dataclass
class Reading:
    """Access the answer, page, input and proposed readings independently."""

    record: dict
    strips: dict[str, Strip]
    prompt: bytes | None

    @property
    def answer(self):
        """Accepted answer only. A printed rejection remains available as emission."""
        return None if self.record["action"] == "declined" else self.emission

    @property
    def emission(self):
        return self.strips.get("answer")

    @property
    def page(self):
        return self.strips["page"]

    @classmethod
    def _receive(cls, result):
        if (
            result["native"] is not True
            or result["release"] != workbook.READERS[result["reader"]]["pin"]
        ):
            raise ValueError("Expected the installed native reader")
        blobs = _decode(result["blobs"])
        rows = {k: Strip._unpack(m, blobs) for k, m in result["strips"].items()}
        declined = result["action"] == "declined"
        # The research conversation reader can emit a learned bank entry
        # meaning "unknown". Keep its exact glyphs apart from any answer.
        printed_decline = declined and result["reader"] == "mixed"
        if printed_decline:
            from .day.workbook_models import TRANSFER
            from .shared_turns import UNKNOWN

            if (
                "answer" not in rows
                or digest(rows["answer"].eqg) != TRANSFER["bank"][UNKNOWN]
            ):
                raise ArithmeticError("Invalid refusal strip")
        if (
            "page" not in rows
            or (declined and not printed_decline) == ("answer" in rows)
            or (declined and result["locations"])
        ):
            raise ArithmeticError("Missing or inconsistent reply")
        for spot in result["locations"]:
            a, b = spot["start"], spot["stop"]
            if not 0 <= a < b <= len(rows["page"]):
                raise ArithmeticError("Invalid selection")
            if (
                spot["kind"] == "quote"
                and rows["page"].ink.cells[a:b]
                != rows.get("original", rows["answer"]).ink.cells
            ):
                raise ArithmeticError("Quotation no longer matches the selected ink")
        prompt = blobs[result["book"]["prompt"]] if result.get("book") else None
        return cls({k: v for k, v in result.items() if k != "blobs"}, rows, prompt)

    def save(self, directory):
        """Write one new private directory. The record is written last."""
        dest = Path(directory)
        files = {}
        for k, strip in self.strips.items():
            name = "decline" if k == "answer" and self.answer is None else k
            files.update(strip.files(name))
        if self.prompt is not None:
            files["prompt.png"] = self.prompt
        files["record.json"] = _json(
            dict(**self.record, files={n: digest(raw) for n, raw in files.items()})
        )
        dest.mkdir(mode=0o700, parents=False, exist_ok=False)
        material(dest, files)
        return dest


@dataclass(frozen=True, slots=True)
class PDFPage:
    """Render one numbered page of a trusted local PDF. No text-layer access."""

    path: Path | bytes
    number: int

    def raster(self):
        import pymupdf
        from .visible_pdf import pixels, render

        if (
            not isinstance(self.number, int)
            or isinstance(self.number, bool)
            or self.number < 1
        ):
            raise ValueError("Choose a positive PDF page number")
        cap = 85 << 20
        if isinstance(self.path, bytes):
            raw = self.path
        else:
            source = Path(self.path)
            if not source.is_file():
                raise ValueError("Select a trusted local PDF file")
            with source.open("rb") as f:
                raw = f.read(cap + 1)
        if len(raw) > cap or not raw.startswith(b"%PDF-"):
            raise ValueError("Select a PDF of at most 85 MiB")
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            picture = render(doc, self.number - 1)
            info = dict(
                pdf=digest(raw),
                number=self.number,
                pages=len(doc),
                dpi=144,
                width=picture.width,
                height=picture.height,
            )
        data = pixels(picture)
        return data, dict(**info, raster=digest(data))


class Reader:
    """One cached native reader at a time. Previous questions are explicit."""

    def __init__(self, reader="cited"):
        if reader not in workbook.READERS:
            raise ValueError("Unknown visual reader")
        self.reader = reader
        self._desk = workbook.Desk()

    def ask(self, page, question, *, previous=None):
        """Pass text, integer IDs, a Path, image bytes, Folio, Strip or EQG bytes.

        For the history reader, page is None for automatic volume selection
        or the name of a locally installed volume.
        """
        pdf = None
        if isinstance(page, PDFPage):
            if self.reader == "history":
                raise ValueError("The illustrated dictionary uses its own volumes")
            page, pdf = page.raster()
        data = dict(
            mode="lens",
            reader=self.reader,
            page=page if self.reader == "history" else _input(page),
            question=_input(question),
            previous=None if previous is None else _input(previous),
        )
        result = Reading._receive(self._desk.answer(data))
        if pdf is not None:
            result.record["document"] = pdf
        return result
