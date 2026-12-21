"""Read the question photograph first, then return the actual illustrated sequence.

Uses one general visual decoder and the retained caption scorer. No
transcript, cue letters or supplied article keys are read from a request.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from radial.stream_shelf import Page
from equisymbol.visible_reply import Carrier
from . import (
    catalogue_law,
    chronology,
    exchange,
    picture_memory,
    prompt,
    surface,
    volume,
)

ASK = (
    "Read the request in the picture. Which one Chinese character is the request about? "
    "Copy that character exactly. Answer with just that single character."
)
START = (
    "Read the request in the picture. The reader wants the historical forms of a Chinese character. "
    "Which order does the reader ask for?\n"
)
ORDERS = (
    "From the oldest form to the newest form.",
    "From the newest form to the oldest form.",
)
END = "\nAnswer with just the letter of the correct option."
LABELS = "AB"
FRAMES = ((0, 0), (0, 1), (1, 0), (1, 1))
MAX_CALLS = 16
GREEDY = 8


def instructions():
    # For the earlier-first description, cross a position and a label.
    for slot, code in FRAMES:
        pair = [(LABELS[code ^ i] + ". " + text) for i, text in enumerate(ORDERS)]
        yield START + "\n".join(pair[:: 1 - 2 * slot]) + END


def titles(book):
    names = set()
    for (raw,) in book.db.execute("select payload from pages order by name"):
        page = Page.from_bytes(raw)
        if volume.han(page.head) and volume.pictures(page):
            names.add(page.head)
    if not names:
        raise ValueError("An illustrated book is required")
    return tuple(sorted(names, key=lambda x: x.encode()))


def index(names):
    alphabet = surface.partner()
    return catalogue_law.Inventory(names, alphabet.joint.alphabet.words, alphabet.stops)


def paint(book, token):
    """Obtain the feedback address strictly from the proposed physical action."""
    alphabet = book.index.joint.alphabet
    if token in surface.STOPS:
        stage = surface.Stroke(
            Folio(()), ("stop", "close")[surface.STOPS.index(token)], 1
        )
    else:
        stage = surface.Stroke(
            alphabet.spelling.render(alphabet.words[token]), "word", 1
        )
    if book.receive(stage) != token:
        raise ArithmeticError("Non-invertible feedback")
    return stage


def visual_title(decision):
    if decision.name is None:
        if decision.witness is not None:
            raise ValueError("Invalid missing witness")
        return None
    book = surface.partner().book()
    steps = [paint(book, t) for t in decision.witness]
    if decision.witness[-1] not in surface.STOPS or any(
        s.boundary != "word" for s in steps[:-1]
    ):
        raise ValueError("Unfinished name")
    result = Carrier.make(lexicon(), book.render(steps))
    if result.unidentified or "".join(result.characters) != decision.name:
        raise ValueError("The name and its measured spelling disagree")
    return result


def marks(processor):
    codes = []
    for name in LABELS:
        ids = processor.tokenizer.encode(name, add_special_tokens=False)
        if len(ids) != 1 or not 0 <= ids[0] < surface.CONTENT:
            raise ValueError("Expected one legal letter")
        code = ids[0]
        board = surface.partner().book()
        mark = Carrier.make(lexicon(), board.render([paint(board, code)]))
        if mark.characters != (name,):
            raise ValueError("Letter does not agree with feedback")
        codes.append(code)
    return codes


def decision(logits, codes):
    if len(logits) != len(FRAMES):
        raise ValueError("Expected four suffixes")
    choices = []
    for values, (_, code) in zip(logits, FRAMES, strict=True):
        free = surface.Surface()
        address = free.step(values)
        x = values[codes].tolist()
        difference = float(x[code]) - float(x[1 - code])
        if not np.isfinite(difference):
            raise ArithmeticError("Invalid contrast")
        choices.append(
            dict(
                logits=x,
                difference=difference,
                address=address,
                free_ink=free.path[0].surface.fingerprint,
                boundary=free.path[0].boundary,
            )
        )
    mean = sum(x["difference"] for x in choices) / len(choices)
    return dict(
        trials=choices, mean=mean, reverse=mean < 0, single=choices[0]["difference"] < 0
    )


def prepare(proc, image):
    plane = prompt.Plane.prepare(proc, image, prompt.ASK)
    return tuple(
        prompt.Prompt(
            prompt.script(proc.tokenizer, [None, t], [plane.length]), (plane,)
        )
        for t in (ASK, *instructions())
    )


def queue(book, base, path):
    history = tuple(book.receive(paint(book, t)) for t in path)
    return prompt.Prompt(base.ids + history, base.planes)


def greedy(read):
    pen = surface.Surface()
    for _ in range(GREEDY):
        pen.step(read(tuple(pen.ids)))
        if pen.closed:
            break
    return pen.finish()


def now(net):
    if net.device.type == "cuda":
        torch.cuda.synchronize(net.device)
    return perf_counter()


@dataclass
class Readout:
    title: catalogue_law.Decision
    letters: Carrier | None
    order: dict
    clocks: dict
    unrestricted: surface.Answer | None = None


@torch.inference_mode()
def predict(reader, inventory, question, *, compare=False, archive=None):
    """The book and the textual key of the question are never passed here."""
    if question.mode != "RGB":
        raise ValueError("Expected a visible page")
    net, proc = reader.net, reader.proc
    book = surface.partner().book()
    tick = now(net)
    base, *others = prepare(proc, question)
    codes = marks(proc)
    saved = picture_memory.PictureMemory(net, base)
    initial = now(net)
    captured = {}

    def observe(history):
        if history not in captured:
            result = saved.read([queue(book, base, history)])
            row = result.logits[0].cpu().numpy()
            captured[history] = row
            if archive is not None:
                archive("name", history, row)
        return captured[history]

    title = inventory.decide(observe, budget=MAX_CALLS)
    letters = visual_title(title)
    named = now(net)
    alternatives = saved.read(others)
    logits = alternatives.logits.cpu().numpy()
    if archive is not None:
        for k, row in enumerate(logits):
            archive("order", (k,), row)
    order = decision(logits, codes)
    finished = now(net)
    control = greedy(observe) if compare else None
    done = now(net)
    costs = dict(
        page=saved.size,
        visual=base.planes[0].length,
        cache_bytes=saved.bytes,
        head_suffix=len(base.ids) - saved.size,
        direction_positions=alternatives.positions,
        distinct_title_calls=len(captured),
        title_calls=len(title.visited),
        visual_s=initial - tick,
        subject_s=named - initial,
        direction_s=finished - named,
        reader_s=finished - tick,
        extra_greedy_s=done - finished,
    )
    return Readout(title, letters, order, costs, control)


def turn(book, allowed, name):
    if name not in allowed:
        return None, "no_title"
    x = book.lookup(name)
    if x is None or x.head != name:
        raise ArithmeticError("A catalogued heading did not address its own page")
    try:
        table, _ = volume.table(book, x)
        table.render()
    except ValueError:
        return None, "unprintable"
    return table, "opened"


@dataclass
class Response:
    about: dict
    question: object
    view: Readout
    status: str
    table: object | None
    reply: chronology.Sequence | None

    @property
    def glyphs(self):
        return self.reply.packet if self.reply is not None else None

    def export(self):
        r = self.reply
        meta = dict(
            version="illustrated-history/1",
            model=self.about,
            title=self.view.title.record(),
            direction=self.view.order,
            clocks=self.view.clocks,
            status=self.status,
            source="catalogue fit edition",
            stop=None,
            rows=[],
        )
        files = {"question.png": png(self.question.picture())}
        files.update(
            {"question/" + k: data for k, data in self.question.assets().items()}
        )
        if self.view.letters is not None:
            files["title.eqg"] = self.view.letters.payload
        if r is not None:
            files["answer.eqg"] = r.packet.payload
            files["answer.png"] = exchange.preview(r.packet.ink)
            files["entry.png"] = png(r.page)
            meta.update(stop="stop", trace=r.trace())
            for j, i in enumerate(r.rows):
                slot = self.table.rows[i - 1]
                name = f"originals/{j}.png"
                files[name] = png(r.packet.ink.cells[j].original())
                meta["rows"].append(
                    dict(
                        row=i,
                        box=r.boxes[i - 1],
                        original=name,
                        label=slot.label,
                        credits=slot.addresses,
                    )
                )
        meta["files"] = {k: sha256(b).hexdigest() for k, b in files.items()}
        return meta, files

    def save(self, path):
        doc, files = self.export()
        exchange.save(path, doc, files)
        return doc


class Catalogue:
    """Use within a volume.library context opened on the same thread."""

    def __init__(self, reader, book):
        self.reader = reader
        self.book = book
        self.allowed = frozenset(titles(book))
        self.inventory = index(self.allowed)
        self.caption = chronology.restore()

    @torch.inference_mode()
    def ask(self, *question):
        with self.reader.lock:
            q = self.reader.compose(*question)
            out = predict(self.reader, self.inventory, q.picture())
            t = perf_counter()
            table, status = turn(self.book, self.allowed, out.title.name)
            response = None
            if table is not None:
                response = chronology.write(
                    table, chronology.observe(self.caption, table), out.order["reverse"]
                )
            out.clocks.update(book_s=perf_counter() - t)
            return Response(self.reader.about, q, out, status, table, response)
