"""Return one extractive answer as original glyphs, independently of spelling.

Use known stream boundaries without running a second boundary detector.
A photograph uses the optical head's inferred reading order. The contextual
reader always consumes the same visual directions and returns an interval.
"""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from equisymbol import leaf, camera_intervals
from equisymbol.ink_span.interval import windows
from equisymbol.reading_on import lens, quote
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading_edition, print_run

from . import pages, placed, runtime


@dataclass(frozen=True)
class Field:
    tape: Folio
    page: Image.Image
    boxes: tuple
    vectors: torch.Tensor
    form: str
    spelling: str | None = None


def project(model, tape):
    """Normalize only the visual inputs. Centre 16 maps to lattice column 4.

    Group into lines of 32 as in the public printed fields. The result has a
    semantic vector even at an empty cell, with no fabricated visible strokes.
    """
    n = len(tape)
    if not 1 <= n <= quote.MAX:
        raise ValueError("Use 1 to 8192 marks")
    eye = model.optical.eye
    language = model.language
    raw = np.zeros(((n + 31) // 32, 32, 1024), np.uint8)
    cache = {}
    for i, g in enumerate(tape.cells):
        row, col = divmod(i, 32)
        if g.digest not in cache:
            cache[g.digest] = 255 - np.asarray(g.visual(32).convert("L"))
        raw[row, :, 32 * col : 32 * (col + 1)] = cache[g.digest]
    if not raw.any():
        raise ValueError("No visible marks")
    x = torch.from_numpy(raw).to(language.marker.device)
    result = []
    for block in x.split(16):
        _, vec = eye(block)
        observed = eye.read(vec[:, 4::8].flatten(0, 1)) @ language.directions
        white = block.reshape(-1, 32, 32, 32).amax((1, 3)).flatten() == 0
        result.append(torch.where(white[:, None], language.marker[0], observed))
    return torch.cat(result)[:n]


def field(model, value, *, question=False):
    value = placed.image(value)
    if isinstance(value, bytes) and not value.startswith(pages.MAGIC):
        if value.startswith(b"%PDF-"):
            raise ValueError("Send a picture or a visible passage")
        value = leaf.photo(value)
    limit = 128 if question else quote.MAX
    if isinstance(value, Image.Image):
        page = leaf.surface(value, True)
        data = camera_intervals.scan(model, page.picture, page.adaptive)
        if not 1 <= len(data) <= limit:
            raise ValueError(f"Expected 1 to {limit} readable marks")
        boxes = tuple(tuple(map(int, r)) for r in data.boxes)
        return Field(
            print_run.recover(page.picture, boxes),
            page.picture,
            boxes,
            data.vectors,
            "image",
        )
    if not isinstance(value, (bytes, str, list)):
        raise ValueError("Supply a picture, text, IDs or a strip")
    if isinstance(value, bytes) and len(value) > leaf.MAXIMUM:
        raise ValueError("Use a shorter tape")
    direct, text = quote.print_field(value)
    if not 1 <= len(direct) <= limit:
        raise ValueError(f"Supply 1 to {limit} visible marks")
    return Field(
        direct.ink,
        direct.picture,
        direct.boxes,
        project(model, direct.ink),
        direct.form,
        text,
    )


def emit(stamp, source, prompt, decision):
    begin, end, score = decision
    marks = len(source.tape)
    if not (0 <= begin < end <= marks and end - begin <= 128 and isfinite(score)):
        raise ArithmeticError("Invalid source interval")
    selected = source.boxes[begin:end]
    choice = Folio(source.tape.cells[begin:end])
    wire = Carrier.make(lexicon(), choice)
    plate, positions = reading_edition.printed(wire)
    files = {
        "answer.png": plate,
        "answer.eqg": wire.payload,
        "source-marked.png": png(leaf.marked(source.page, selected)),
    }
    runtime.verify(wire.payload, plate, positions, choice)
    records = {}
    for name, v in (("source", source), ("question", prompt)):
        raw = Carrier.make(lexicon(), v.tape).payload
        picture = png(v.page)
        runtime.verify(raw, picture, v.boxes, v.tape)
        files[name + ".eqg"] = raw
        files[name + ".png"] = picture
        records[name] = dict(form=v.form, boxes=v.boxes, visible=len(v.tape))
    left = max(0, begin - 32)
    right = min(end + 32, marks)
    view, rects = print_run.proof(Folio(source.tape.cells[left:right]))
    files["excerpt.png"] = png(leaf.marked(view, rects[begin - left : end - left]))
    if sum(map(len, files.values())) > 44 << 20:
        raise ValueError("Use a shorter passage")
    copied = source.spelling[begin:end] if source.spelling is not None else None
    if copied is not None and tuple(map(lens.paint, copied)) != choice.cells:
        raise ArithmeticError("Copy text differs from the original marks")
    location = dict(
        answer=(begin, end),
        quotation=(left, right),
        windows=sum(1 for _ in windows(marks, len(prompt.tape))),
        score=float(score),
    )
    report = dict(
        format="EquiSymbol/Highlight/1",
        mode="highlight",
        task="highlight",
        stop="interval",
        complete=True,
        length=len(choice),
        copy=copied,
        marks=marks,
        positions=positions,
        boxes=selected,
        fields=records,
        model=stamp,
        location=location,
        sha256={k: pages.sha(v) for k, v in files.items()},
    )
    return runtime.Envelope(report, files)


class Reader:
    def __init__(self, desk):
        self.desk = desk
        self.model = desk.adaptive
        if (
            self.model is None
            or self.model.training
            or self.model.optical is not desk.reader.model.optical
            or self.model.language is not desk.reader.model.language
        ):
            raise ValueError("Load one photographic Transfer reader in inference mode")
        self.stamp = {
            **desk.stamp,
            "boundary": "given centres or estimated sites",
            "research_only": True,
        }

    @torch.inference_mode()
    def __call__(self, page, question):
        t = perf_counter()
        prompt = field(self.model, question, question=True)
        source = field(self.model, page)
        loaded = perf_counter()
        choice = self.model.language.passage(source.vectors, prompt.vectors)
        selected = perf_counter()
        out = emit(self.stamp, source, prompt, choice)
        out.record["seconds"] = dict(
            eyes=loaded - t,
            select=selected - loaded,
            delivery=perf_counter() - selected,
        )
        return out


def restore(composed=None, navigator=None):
    """Use the loaded CPU reader if composition or search already owns it."""
    if composed is not None:
        desk = composed.net.base.desk
    elif navigator is not None:
        # Search can also be loaded without a writer or an installed gallery.
        from types import SimpleNamespace
        from equisymbol.leaf.release import endpoints

        core = navigator.reader.base.base.room.reader
        stamp, _, _ = endpoints(None, True)
        desk = SimpleNamespace(
            stamp=dict(stamp, source_cuts=True),
            adaptive=camera_intervals.Model(core.optical, core.language).eval(),
            reader=SimpleNamespace(model=core),
        )
    else:
        desk = leaf.restore("cpu", study=True)
    return Reader(desk)
