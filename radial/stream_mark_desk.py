"""Inspect physical cells, with optional comparison to historical drawings.

The initial call exports an image only. Opening the anonymous gallery loads
no language model or classifier directions. Reading a name is a separate call.
"""

from __future__ import annotations

from functools import cached_property
import json

from . import stream_canvas_desk as io
from .stream_folio import Folio
from .stream_ink_sheet import sheet, unpack
from .stream_selection_base import ROOT, asset
from .stream_sign_volume import OUTPUT, Volume


VERIFIED = "9ae801b0d5ea2532db7c19eefde22a26003567b5fd53409ce4a6b7c97e6d7a87"


def local_index(root=ROOT):
    if not VERIFIED:
        return None
    report = json.loads(asset(root, OUTPUT / "replay.json", VERIFIED).read_bytes())
    if not (report["qualifies"] and report["without_spelling"]):
        return None
    installed = json.loads(asset(root, OUTPUT / "index.json", report["index"]).read_bytes())
    for name, pin in installed["bindings"].items():
        asset(root, name, pin)
    return report["index"]


class Drawer:
    def __init__(self, joint):
        self.joint = joint
        self._eye = None
        self._named = None

    @cached_property
    def pin(self):
        return local_index()

    def reader(self, *, letters):
        if not self.pin:
            raise ValueError("The local drawing comparison is unavailable.")
        if letters and self._named is None:
            if self._eye is not None:
                self._eye.close()
                self._eye = None
            self._named = Volume.load(self.pin)
        if letters:
            return self._named
        if self._eye is None:
            if self._named is not None:
                named = self._named
                # Share only the eye, addresses and fetch method with this view.
                self._eye = Volume(named.eye, named.shelf, None, (), named.get, named.cuts)
            else:
                self._eye = Volume.load(self.pin, pictures_only=True)
        return self._eye

    def close(self):
        for k in ("_eye", "_named"):
            record = getattr(self, k)
            if record is not None:
                record.close()
                setattr(self, k, None)

    def inspect(self, cell):
        page = Folio((cell,))
        doc = sheet(page)
        if unpack(doc).fingerprint != page.fingerprint:
            raise ValueError("Display altered the selected image.")
        return dict(
            width=cell.width,
            height=cell.height,
            digest=cell.digest,
            page=io.package(page),
            sheet=io.data(doc),
        )

    def handle(self, obj):
        # No name, original address, prior result, confidence or text is accepted.
        io.only(obj, "png", "view")
        from .stream_written_desk import unlabelled, flatten

        glyphs = flatten(unlabelled(dict(png=[obj["png"]], events=[1])))
        if len(glyphs) != 1:
            raise ValueError("Expected one picture")
        src = glyphs.cells[0]
        view = obj["view"]
        if view == "detail":
            item = self.inspect(src)
            item["input_bytes"] = len(io.raw(obj["png"]))
            item["compare"] = bool(self.pin)
            return item
        if view == "code":
            return io.recording(self.joint, glyphs)
        if view not in ("picture", "reading"):
            raise ValueError("Unknown mark operation")
        if min(src.width, src.height) < 2:
            raise ValueError("Choose a larger picture")
        result = self.reader(letters=view == "reading").read(src)
        if result.source != src:
            raise ValueError("Source mismatch")
        if view == "reading":
            return dict(
                source=src.digest,
                proposals=result.candidates,
                name=result.candidates[0] if result.letter.accepted else None,
                **result.letter.as_dict(),
            )
        return dict(
            source=src.digest,
            history=result.historical,
            nearest=self.inspect(result.example) if result.example is not None else None,
            returned=result.answer.digest,
            **result.image.as_dict(),
        )
