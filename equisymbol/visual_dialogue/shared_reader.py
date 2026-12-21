"""Use one visual language model for open writing and for decisions among drawings.

A scene uses the photographed text study's input projection. A choice copies the
actual option after the model writes its command. Both keep their inputs as
editable, unlabelled packets. No source transcriptions are required.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.util import find_spec
from typing import Mapping

import torch
from PIL import Image

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from equisymbol.visible_reply import Carrier
from . import (
    diagram_coupling as diagram,
    diagram_reader,
    exchange,
    ink_writer,
    prompt,
    reading,
    session,
    sightline,
    reading_field,
)

SUFFIX = "\nAnswer the question using a single word or phrase."
MEASUREMENTS = ("printed", "typed", "conventional", "three", "crossed")


def whole(sheet):
    """A spatial page stays a single rectangle in a one-dimensional answer.

    Its editable cells, background and geometry are delivered separately.
    """
    return (
        sheet.glyphs
        if sheet.page is None
        else Folio((Glyph.from_image(sheet.picture()),))
    )


def picture_prompt(proc, sheet, question, *, sight):
    """Form one fresh scene request. Use only literal recoveries for direct input."""
    line = None if sight else question.lexical(proc.tokenizer)
    images = [prompt.Plane.prepare(proc, sheet.picture(), prompt.PAGE)]
    if line is None:
        images.append(prompt.Plane.prepare(proc, question.picture(), prompt.ASK))
    ids = prompt.script(
        proc.tokenizer,
        prompt.roles(line, True, line is None),
        [im.length for im in images],
    )
    return prompt.Prompt(ids, tuple(images)), line


@dataclass(frozen=True)
class Selection:
    about: Mapping
    source: reading.Input
    question: reading.Input
    options: tuple[reading.Input, ...]
    method: str
    result: diagram_reader.Selection

    @property
    def answer(self):
        return self.result.answer

    @property
    def index(self):
        return self.result.index

    @property
    def plate(self):
        """Actual type used on the sheet, or an unaltered positioned image.

        In the typed control it is a preview with the same rendering. Preserve
        the editable input separately, including exact code tiles and spaces.
        """
        return (
            whole(self.answer) if self.answer.page is not None else self.answer.visual()
        )

    def export(self):
        out = self.result
        selected = Carrier.make(lexicon(), whole(out.answer))
        plate = Carrier.make(lexicon(), self.plate)
        cmd = Carrier.make(lexicon(), whole(out.command))
        files = {
            "answer.eqg": selected.payload,
            "answer.png": png(self.answer.picture()),
            "plate.eqg": plate.payload,
            "command.eqg": cmd.payload,
            "command.png": png(out.command.picture()),
        }
        entries = {
            "page": self.source,
            "question": self.question,
            "answer": self.answer,
            **{f"option-{i}": sheet for i, sheet in enumerate(self.options)},
        }
        for key, sheet in entries.items():
            files.update({f"{key}/{k}": data for k, data in sheet.assets().items()})
        files["page.png"] = png(self.source.picture())
        files["question.png"] = png(self.question.picture())
        # Keep the exact public plates through which the alternatives were seen.
        # The typed control received only text after reading the common stream.
        if self.method != "typed":
            choices = diagram.Choices(self.question, self.options)
            layouts = (
                diagram.TOGETHER if self.method == "conventional" else diagram.CROSSED
            )
            for i, pose in enumerate(layouts[: len(out.observations)]):
                files[f"sheet-{i}.png"] = png(choices.sheet(pose).image)
        else:
            files["typed.txt"] = diagram.lexical(
                self.question.spelling(), tuple(a.spelling() for a in self.options)
            ).encode("utf-8")
        metadata = dict(
            version="visible-choice/2",
            model=self.about,
            task="selection",
            method=self.method,
            index=self.index,
            selection="Selected original option. The model emits a command among four glyphs.",
            option_text=self.options[self.index].spelling(),
            selected=selected.ink.fingerprint,
            plate=plate.ink.fingerprint,
            preview_only=self.method == "typed",
            command=cmd.ink.fingerprint,
            raw=out.observations,
            scores=out.scores,
            costs=out.costs,
            inputs={k: v.inspect() for k, v in entries.items()},
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        return metadata, files

    def save(self, path):
        metadata, files = self.export()
        exchange.save(path, metadata, files)
        return metadata


def illustrated_edition():
    """Fail before a large restore when the local collection is missing."""
    missing = FileNotFoundError(
        "Illustrated sequences need the full checkout and the separate local book. "
        "Omit --drawings for ordinary reading."
    )
    if find_spec(__package__ + ".volume") is None:
        raise missing
    from . import volume

    if not volume.CATALOGUE.is_file() or not volume.TILES.is_file():
        raise missing
    return volume


class Reader(sightline.Reader):
    """One camera, vision stack, language model, feedback alphabet and model lock."""

    @contextmanager
    def books(self):
        """Open the separately supplied illustrated edition. Reuse this model."""
        if self.about.get("arm", "original") != "original":
            raise ValueError("Illustrated sequences use the original model")
        volume = illustrated_edition()
        from . import pictured_catalogue

        with volume.library() as book:
            yield pictured_catalogue.Catalogue(self, book)

    def inspect(self, value):
        # PIL images are ingress only. Packets retain the visible pixels.
        if isinstance(value, Image.Image):
            value = png(value)
        return super().inspect(value)

    def compose(self, *parts):
        return super().compose(
            *(png(p) if isinstance(p, Image.Image) else p for p in parts)
        )

    @torch.inference_mode()
    def photograph(
        self, *parts, page, sight=False, phrase=False, limit=32, before_feedback=None
    ):
        """Read a photograph or a packet. Add the short-phrase instruction only on request."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Choose 1 to 512 decisions")
        with self.lock:
            q = self.compose(*parts)
            if phrase:
                line = q.lexical(self.proc.tokenizer)
                if line is None:
                    raise ValueError(
                        "Include the short-phrase request in the picture itself"
                    )
                q = reading.take(line + SUFFIX)
            sheet = self.inspect(page)
            request, line = picture_prompt(self.proc, sheet, q, sight=sight)

            def stroke(i, t, mark):
                if i != 0:
                    raise RuntimeError("Unexpected batch")
                before_feedback(t, mark)

            (ans,) = ink_writer.write(
                self.net,
                [request],
                limit=limit,
                before_feedback=None if before_feedback is None else stroke,
            )
            event = (
                line
                if line is not None
                else session.View(q.picture(), request.planes[-1], q.page, q.glyphs)
            )
            result = session.Result(
                ans, event, "photograph", len(request.ids), 0, False, False
            )
            return sightline.Reply(
                self.about,
                reading.Turn(q, sheet, line is not None, result),
                "photograph",
                limit,
                tuple(map(reading_field.shape, request.planes)),
            )

    @torch.inference_mode()
    def choose(self, *parts, page, options, method="printed"):
        """Return one actual option, including anonymous marks. A zero-based index is recorded."""
        if method not in MEASUREMENTS:
            raise ValueError("Unknown way to present the alternatives")
        if not isinstance(options, (list, tuple)) or len(options) != 4:
            raise ValueError("Supply four ordered alternatives")
        with self.lock:
            sheet = self.inspect(page)
            q = self.compose(*parts)
            items = tuple(self.inspect(o) for o in options)
            if method == "typed":
                words = tuple(t.lexical(self.proc.tokenizer) for t in (q, *items))
                if any(t is None for t in words):
                    raise ValueError("Only exact spelling allows a typed comparison")
                task, opts = words[0], words[1:]
            else:
                task, opts = q, items
            out = diagram_reader.Reader(self.net, self.proc).select(
                sheet.picture(), task, opts, method
            )
            if not 0 <= out.index < 4:
                raise ValueError("Invalid index from selector")
            if out.answer != diagram.held(opts[out.index]):
                raise ValueError("The decision refers to another glyph stream")
            # The typed control receives exact strings. Its typeset holding
            # image can have a different glyph count, e.g. a combined accent.
            # The command addresses the original packet in all five readings.
            if method == "typed":
                out = replace(out, answer=items[out.index])
            return Selection(self.about, sheet, q, items, method, out)
