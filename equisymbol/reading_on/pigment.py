"""Read regular printed marks by outline and resolve copies at physical addresses.

No inverse boxes, character labels, or externally supplied identities enter the
registration. The legacy scanner and original writer are retained as a fallback.
"""

from dataclasses import replace
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from equisymbol import leaf
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading_edition
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png

from . import canvas as cv, lens, live, model
from .print_grid import Grid, silhouette


def outline(mark):
    if (mark.width, mark.height) != (32, 32):
        raise ValueError("A registered mark must have width and height 32")
    return np.packbits(silhouette(mark.original())).tobytes()


def project(field):
    if field.form != "registered":
        return field
    shapes = Folio(
        tuple(Glyph.from_image(cv.expand(outline(mark))) for mark in field.ink.cells)
    )
    return replace(field, ink=shapes)


def address(field, rects):
    ink = Folio(tuple(Glyph.from_image(field.crop(b)) for b in rects))
    return lens.Field(ink, field, tuple(rects), None, "registered", [])


def resolve(physical, abstract, route):
    if route["op"] == "draw":
        return abstract
    field = physical[route["field"]]
    index = route["index"]
    if not 0 <= index < len(field) or tuple(route["box"]) != tuple(field.boxes[index]):
        raise ArithmeticError("A copy did not resolve to its source")
    mark = field.ink.cells[index]
    identical = (
        lens.packed(abstract) == outline(mark)
        if field.form == "registered"
        else abstract == mark
    )
    if not identical:
        raise ArithmeticError("The observed mark differs from its nominated shape")
    return mark


def display(page, record, physical):
    _, _, trace, selected = live.visible(page, record)
    cells = tuple(
        resolve(physical, page.mark(identity), step)
        for identity, step in zip(record["marks"], trace[:-1], strict=True)
    )
    packet = Carrier.make(lexicon(), Folio(cells))
    picture, places = reading_edition.printed(packet)
    for step, mark, box in zip(trace[:-1], cells, places, strict=True):
        step.update(outline_image=step["image"], image=mark.digest, rect=box)
    return packet.payload, picture, trace, selected


class Reader:
    """Opt-in application for two independent fields, each printed, typed or anonymous."""

    def __init__(self, base):
        self.base = base
        self.grid = Grid(base.room.table)

    def field(self, value):
        if not isinstance(value, Image.Image):
            return lens.direct(value), None
        loc = self.grid.locate(value)
        if loc.status == "ready":
            return address(value, loc.boxes), loc.report()
        return lens.read_page(
            self.base.room.reader, value, False, self.base.scanner
        ), loc.report()

    @torch.inference_mode()
    def read(self, passage, question, *, limit=model.LIMIT):
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= model.LIMIT
        ):
            raise ValueError("Use one to 96 marks")
        if question is None:
            raise ValueError("Supply separate passage and question fields")
        tic = perf_counter()
        p, ps = self.field(passage)
        q, qs = self.field(question)
        if not len(p) or not len(q):
            raise ValueError("Unreadable or empty page or question")
        if len(q) > 128 or len(p) + len(q) > 509:
            raise ValueError(
                "Use at most 128 question marks and 509 observed marks in total"
            )
        room = self.base.room
        page = lens.Page.open(room, project(p), project(q))
        src, lengths, counts = cv.inputs([(page.passage, page.question)], room.device)
        enc = model.features(room.reader.language, page.basis, src, lengths, counts)
        paths = self.base.writer.generate(page.basis, src, enc, limit=limit)
        (rec,) = cv.unpack(paths, limit)
        fields = {"source": p, "question": q}
        payload, img, routes, attn = display(page, rec, fields)
        output = {"answer.eqg": payload, "answer.png": img}
        obs = {}
        for key, field in fields.items():
            output[key + ".eqg"] = Carrier.make(lexicon(), field.ink).payload
            output[key + ".png"] = png(field.picture)
            output[key + "-marked.png"] = png(leaf.marked(field.picture, attn[key]))
            obs[key] = dict(
                form=field.form,
                boxes=field.boxes,
                reliability=field.reliability,
                registration=ps if key == "source" else qs,
            )
        report = dict(
            status="complete" if rec["stop"] == "eos" else "cap",
            stop=rec["stop"],
            length=rec["length"],
            task="compose",
            marks=len(p),
            fields=obs,
            boxes=attn["source"],
            trace=routes,
            local_shapes=len(page.local),
            limit=limit,
            projection="registered silhouettes with physical copy witnesses",
        )
        return leaf.finish(report, output, self.base.stamp, tic)
