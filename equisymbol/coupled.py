"""A single visual question with editable answer glyphs and two spatial readouts.

The same resident backbone also supports plain dialogue and a local illustrated
edition. A turn never borrows a key/value cache from another set of weights.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from . import read_region, quote_print, reading_desk, sightline_model
from .visible_reply import Carrier
from .visual_dialogue import (
    exchange,
    regional_evidence,
    print_location,
    reading_notebook,
)


@dataclass(frozen=True)
class Inspection:
    """The answer, selected fine-scale word and large-scale estimate of its support."""

    area: read_region.RegionAnswer
    word: quote_print.Selection

    def __post_init__(self):
        if self.area.reading.reply is not self.word.reply:
            raise ValueError("The two spatial decisions require one shared response")

    @property
    def answer(self):
        return self.word.answer

    @property
    def crop(self):
        return self.word.crop

    def export(self):
        record, data = self.area.export()
        mark = self.word.crop.ink.cells[0]
        photo = self.word.reply.turn.page.picture()
        region = record["region"]
        if (
            len(self.word.crop.ink) != 1
            or mark.digest
            != Glyph.from_image(print_location.crop(photo, self.word.bounds)).digest
        ):
            raise ValueError("Word and original photo differ")
        files = {"word.eqg": self.word.crop.payload, "word.png": png(mark.original())}
        record["files"].update({k: sha256(v).hexdigest() for k, v in files.items()})
        record.update(
            version="coupled-reading/1",
            selection=dict(
                model=self.word.digest,
                rule=self.word.mode,
                box=self.word.bounds,
                source=region["source"],
                mark=mark.digest,
                size=list(photo.size),
                note="Always returns a crop. Verify that the full image contains the requested word.",
            ),
        )
        return record, data | files

    def save(self, folder):
        meta, assets = self.export()
        exchange.save(folder, meta, assets)
        return meta


def _both(reader, area, word, obs, hw):
    """Apply a fine-scale head to the exact observation that produced the region."""
    reply = area.reading.reply
    if (
        reader is not word.reader
        or reader.about["adapter_sha256"] != reply.about["adapter_sha256"]
        or reply.grids[0] != hw
    ):
        raise ValueError("Invalid shared observation")
    picture = reply.turn.page.picture()
    raw = print_location.raw(word.net, regional_evidence.prepare(obs, hw), hw)
    box = print_location.locate(raw, hw, picture.size).box
    single = Glyph.from_image(print_location.crop(picture, box))
    strip = Carrier.make(lexicon(), Folio((single,)))
    about = dict(reply.about)
    components = dict(about["components"], printed_address=word.count)
    about.update(components=components, parameters=sum(components.values()))
    reply = replace(reply, about=about)
    area = replace(area, reading=replace(area.reading, reply=reply))
    selection = quote_print.Selection(reply, strip, box, word.mode, word.pin)
    return Inspection(area, selection)


class Gate:
    """Serialise the whole attachment interval, including failures in callbacks."""

    def __init__(self, reader, delta):
        self.base = reader
        self.delta = delta
        self.active = False

    @contextmanager
    def turn(self, ink=False):
        with self.base.lock:
            if self.active or self.delta.in_use:
                raise RuntimeError("Finish the open turn before starting another")
            self.active = True
            try:
                if ink:
                    with self.delta.apply_to(self.base.net.model):
                        yield
                else:
                    yield
            finally:
                self.active = False


def instrument(reader):
    if (
        reader.about.get("arm") != "original"
        or reader.about.get("adapter_sha256") is not None
        or reader.allowed
    ):
        raise ValueError("Use a plain reader without a previous adaptation")
    delta, pin = sightline_model.restore(reader, "ink")
    adapted = copy(reader)
    parts = dict(
        reader.about["components"],
        adaptation=sum(p.numel() for p in delta.parameters()),
    )
    adapted.about = dict(
        reader.about,
        arm="ink",
        source=reader.about["source"] + " + ink (research)",
        components=parts,
        parameters=sum(parts.values()),
        adapter_sha256=pin,
    )
    if adapted.net is not reader.net or adapted.lock is not reader.lock:
        raise RuntimeError("A single backbone and lock are required")
    return Gate(reader, delta), adapted


class Dialogue:
    """An independent ordinary conversation. No evidence request changes a branch."""

    def __init__(self, gate):
        self._gate = gate
        self._history = reading_notebook.Notebook(gate.base)

    def ask(self, *question, **options):
        with self._gate.turn():
            return self._history.ask(*question, **options)

    def forget(self):
        with self._gate.turn():
            self._history.close()


class Reader:
    def __init__(self, desk):
        self._desk = desk
        self._gate, self._ink = instrument(desk.reader)
        self._area = read_region.Reader(self._ink)
        self._word = quote_print.Reader(self._ink)
        self._forms = None

    @property
    def about(self):
        info = self._desk.about()
        parts = dict(info["components"])
        extra = dict(
            ink_update=self._ink.about["components"]["adaptation"],
            area_head=sum(
                p.numel() for m in self._area.models.values() for p in m.parameters()
            ),
            word_head=self._word.count,
        )
        if self._forms is not None:
            extra["amount_reader"] = self._forms.parameters
        if set(parts) & set(extra):
            raise ValueError("Duplicate parameter ledger")
        parts.update(extra)
        return dict(
            info,
            components=parts,
            parameters=sum(parts.values()),
            inspection_weights=self._ink.about["adapter_sha256"],
            operation="general reader with optional visual evidence",
        )

    def conversation(self):
        return Dialogue(self._gate)

    def ask(self, *question, **options):
        """Plain text or visible input. Pass sight=True to print a typed question."""
        with self._gate.turn():
            return self._gate.base.read(*question, **options)

    def forms(self, *question):
        """Consult the illustrated edition without attaching the picture update."""
        with self._gate.turn():
            return self._desk.book.ask(*question)

    @torch.inference_mode()
    def inspect(
        self, *question, page, typed=False, phrase=True, limit=32, before_feedback=None
    ):
        """One photograph, one independent answer and two predicted spatial supports."""
        with self._gate.turn(ink=True):
            results, obs, hw = self._area.inspect(
                *question,
                page=page,
                typed=typed,
                phrase=phrase,
                limit=limit,
                before_feedback=before_feedback,
            )
            return _both(self._ink, results[self._area.rules[0]], self._word, obs, hw)

    def amounts(self, page):
        """Return all five fields with their marks. This route uses no language pass."""
        from .visual_dialogue import receipts
        from .answer_with_region import reveal_packet
        from .visual_dialogue.transfer_amounts import photo
        from PIL import Image

        with self._gate.turn():
            page = reveal_packet(page)
            image = (
                photo(png(page))
                if isinstance(page, Image.Image)
                else photo(page)
                if isinstance(page, bytes)
                else self._gate.base.inspect(page).picture()
            )
            if self._forms is None:
                self._forms = receipts.Reader.load(device="cpu", condition="joint")
            return self._forms.page(image.convert("RGB"))


@contextmanager
def opened(device="0", folder=None):
    with reading_desk.opened(device, folder) as engine:
        yield Reader(engine)
