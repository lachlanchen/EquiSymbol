"""Ask a fresh visual question, then remove any page without running the model again.

Reader.open divides a PDF or a document into reading regions. Reader.sheets is
for ordered, already separated pages. All answers retain the original ink.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from PIL import Image

from radial.stream_folio import Folio, png
from . import continuous_page as cp, long_paper, page_effect as effect
from . import paper_packets as packet, paper_reader as paper, printed_paper
from . import sweep_attention as law, turn_reader
from .document_eye import runtime
from .paired_capture import Camera

PAIR = "e8007c9e5b740be7751f777325aeda71b2d2ab838417a8fee4d9b5cdebd813ef"
GRID = "84867a53064acd6a27704a5a2a05192cd351c849eec5ab8f9d0fe535bf17f775"


def source(x):
    """Paths open files. A Python string is always the content."""
    if isinstance(x, Path):
        payload = paper.load_file(x)
        if x.suffix.lower() == ".json":
            if len(payload) > 1_048_576:
                raise ValueError("Too many IDs")
            payload = json.loads(payload)
            if not isinstance(payload, list):
                raise ValueError("Use a JSON array of native token IDs")
        x = payload
    if isinstance(x, (list, tuple)):
        if not 1 <= len(x) <= 16384 or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in x
        ):
            raise ValueError("Supply native token IDs as a nonempty integer sequence")
    return paper.as_print(x)


def _choose(key, available):
    if not isinstance(key, int) or isinstance(key, bool) or key not in available:
        raise ValueError("Choose a page with a readable field")
    return available[key]


class Reader:
    def __init__(self, base, camera):
        self.lines = cp.Reader(base, camera)
        self.printed = printed_paper.Reader(base, camera)

    @classmethod
    def load(cls, *, device="cpu", root=None):
        """Use the existing Root reader or restore the verified local release."""
        path = turn_reader.DEFAULT.parent / "paired-type"
        base = (
            paper.Reader.load(device=device)
            if root is None
            else paper.Reader.shared(root)
        )
        return cls(
            base,
            Camera.load(
                path / "pair.safetensors",
                PAIR,
                "pair",
                path / "grid.json",
                GRID,
                device,
            ),
        )

    def open(self, item, *, first=1, last=None):
        """Open a PDF, an image, text, native IDs or a glyph stream."""
        item = source(item)
        with self.lines.body.lock:
            doc = long_paper.open_volume(
                self.printed, item, first=first, last=last, always=True
            )
        return Book(
            cp.Volume(self.lines, doc.index.sources, doc.errors),
            doc.addresses,
            doc.meta,
            doc.views,
        )

    def sheets(self, items):
        """Open pre-separated images or streams, one reading field per page."""
        if isinstance(items, (bytes, str, Image.Image, Folio, Path)):
            raise ValueError("Use open for a single document")

        def fields():
            for i, x in enumerate(items):
                if i >= law.PAGES:
                    raise ValueError("Too many pages")
                value = source(x)
                if isinstance(value, bytes) and value.startswith(b"%PDF-"):
                    raise ValueError("Open each PDF as a document")
                yield value

        vol = self.lines.open(fields())
        total = len(vol.fields) + len(vol.missing)
        addresses = [paper.Address(i, page=i + 1) for i in range(total)]
        return Book(
            vol,
            addresses,
            dict(channel="sheets", sheets=[dict(page=i + 1) for i in range(total)]),
        )


class Book:
    def __init__(self, volume, addresses, meta, views=None):
        self.volume = volume
        self.addresses = tuple(addresses)
        self.views = views
        self.meta = meta
        self.unit = {"text": "line", "glyphs": "block"}.get(meta["channel"], "page")
        if len(addresses) != len(volume.fields) + len(volume.missing):
            raise ArithmeticError("Missing address")
        self.pages = tuple(self.number(i) for i in volume.fields)

    def number(self, i):
        a = self.addresses[i]
        return a.page if a.page is not None else a.field + 1

    def ask(self, question):
        """Run Uniform and compute interventions. No history or labels are used."""
        return Inspection(self, self.volume.inquiry(source(question)))

    def match(self, question):
        """Retain the trained one-field search as a separate comparison."""
        return self.volume.ask(source(question), mode="match")


class Inspection:
    def __init__(self, book, call):
        self.book, self._call = book, call
        self.full = call.read("uniform")
        self.answer = self.full.output
        self.original = effect.Answer.native(self.full.action)
        self._fields = tuple(call.readings[j] for j in range(len(book.pages)))
        self.effects = {x.page: x for x in effect.remove(self._fields, book.pages)}
        field = self.original.field
        self.test_page = (
            book.pages[field]
            if field is not None
            else max(self.effects, key=lambda p: self.effects[p].quotation_mass)
        )

    def without(self, page):
        """Return one result with all fields on the specified page omitted."""
        result = _choose(page, self.effects).result
        if result is None:
            return None
        keep = tuple(i for i, p in enumerate(self.book.pages) if p != page)
        action = law.Action(
            result.field,
            result.start,
            result.stop,
            result.word,
            result.probability,
            result.bank_mass,
            result.log_partition,
            keep,
        )
        answer, field = self._call._copy(action)
        return cp.Result(
            answer, field, action, sum(self._fields[i].windows for i in keep), "uniform"
        )

    def _address(self, a):
        if a is None:
            return None
        if a.word is not None:
            return dict(kind="inventory", word=a.word)
        index = self.book.volume.fields[a.field]
        location = self.book.addresses[index]
        return dict(
            kind="quotation",
            unit=self.book.number(index),
            region=index,
            address=asdict(location),
            start=a.start,
            end=a.stop,
            offset=location.offset + a.start,
        )

    def _put(self, r, files, prefix):
        if r is None:
            return None
        raw, shown = r.output.packets()
        info = dict(
            location=self._address(effect.Answer.native(r.action)),
            probability=r.action.probability,
            inventory_mass=r.action.bank_mass,
            answer=packet._stream(files, prefix + "answer", raw, plate=True),
            proposal=packet._stream(files, prefix + "proposal", shown, plate=True),
            windows=r.windows,
        )
        if r.field is None:
            return info
        # Preserve raw cuts separately from the machine's projected reading.
        region = self.book.volume.pages[r.action.page]
        address = self.book.addresses[r.field]
        if region.cuts is not None:
            info["inserted"] = [
                k
                for k, cut in enumerate(region.cuts[r.action.start : r.action.end])
                if cut[5]
            ]
        context = packet._region(files, prefix + "context", region)
        boxes = context.get("boxes")
        if boxes is not None:
            cuts = boxes[r.action.start : r.action.end]
            if r.output.boxes is not None and r.output.boxes != cuts:
                raise ArithmeticError("Changed crop")
            if context["photo"]:
                pic = region.original.convert("RGB")
            else:
                from io import BytesIO

                with Image.open(BytesIO(files[prefix + "context.png"])) as sheet:
                    pic = sheet.convert("RGB")
            context["highlight"] = packet._save(
                files, prefix + "highlight.png", png(runtime.overview(pic, cuts))
            )
        info["context"] = context
        if address.rectangle is not None and self.book.views is not None:
            (w, h), thumb = self.book.views[address.page]
            x, y, a, b = address.rectangle
            box = (
                x * thumb.width / w,
                y * thumb.height / h,
                a * thumb.width / w,
                b * thumb.height / h,
            )
            info["overview"] = packet._save(
                files,
                prefix + "overview.png",
                png(runtime.overview(thumb.convert("RGB"), [box])),
            )
        return info

    def pack(self, *, drop=None, compare=False):
        """Produce original glyphs, optional readings and an offline inspection card."""
        from .volume_card import render

        page = self.test_page if drop is None else drop
        after = self.without(page)
        files = {}
        book = self.book
        missing = [
            dict(region=k, unit=book.number(k), reason=v)
            for k, v in sorted(book.volume.missing.items())
        ]
        inactive = [
            s["page"] for s in book.meta["sheets"] if s["page"] not in self.effects
        ]
        detail = dict(
            format="volume/1",
            camera=PAIR,
            root=paper.ROOT,
            mode="uniform",
            unit=book.unit,
            channel=book.meta["channel"],
            unreadable=missing,
            no_readings=inactive,
            regions=len(book.pages),
            marks=sum(book.volume.counts),
            inquiry=packet._region(files, "question", self._call.query),
            full=self._put(self.full, files, ""),
            removed=page,
            after=self._put(after, files, "after-"),
            effects=[
                dict(
                    unit=x.page,
                    quotation_mass=x.quotation_mass,
                    location=self._address(x.result),
                    fallback=x.fallback,
                    probability=None if x.result is None else x.result.probability,
                    changed=None
                    if x.result is None
                    else x.result.identity != self.original.identity,
                )
                for x in self.effects.values()
            ],
        )
        if compare:
            detail["match"] = self._put(self._call.read("match"), files, "match-")
            detail["match_model"] = paper.MATCH
        packet._save(files, "index.html", render(detail))
        return runtime.Envelope(detail, files)
