"""Quoting a dictionary by two visual choices, with physical glyph output.

The catalogue is the user's structured reference work. The symbol inventory
only opens the requested heading. No value text enters either neural module.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from safetensors.torch import load
import torch

from radial.stream_folio import Folio, Glyph, png
from . import glance, volume, visual_subject, shape_names
from .spot_ink import sample


@dataclass(frozen=True)
class Sheet:
    picture: Image.Image
    boxes: tuple
    channel: tuple

    @classmethod
    def print(cls, table):
        picture, boxes = table.render()
        channel = tuple(Glyph.from_image(picture.crop(box)) for box in boxes)
        if channel != tuple(row.ink for row in table.rows):
            raise ValueError("The printed rectangles lost ink")
        return cls(picture, boxes, channel)

    def reply(self, decision):
        if decision.address is None:
            return None
        return self.channel[decision.address]


@dataclass(frozen=True)
class Decision:
    scores: tuple = ()
    address: int | None = None

    def emit(self, channel):
        """The identical decision also works with values in another alphabet."""
        if self.address is None:
            return None
        if len(channel) != len(self.scores):
            raise ValueError("Wrong number of value slots")
        return channel[self.address]


def address(scores):
    if len(scores) == 0:
        return Decision()
    vals = np.asarray(scores, np.float64)
    if vals.ndim != 1 or not np.isfinite(vals).all():
        raise ValueError("Invalid scores")
    return Decision(tuple(map(float, vals)), int(vals.argmax()))


def printed(page):
    rules = glance.detect(page)
    if rules is None:
        return
    try:
        return rules.labels(page)
    except ValueError:
        return


@torch.inference_mode()
def find(selector, question, picture):
    """Accept only the two pictures. Return an address, with no region codes."""
    headings = printed(picture)
    if headings is None:
        return Decision()
    try:
        q = sample(question)
    except ValueError:
        return Decision()
    h, w = q.shape
    padded = np.zeros((((h + 31) // 32) * 32, ((w + 63) // 64) * 64), dtype=np.uint8)
    padded[:h, :w] = q
    place = next(selector.parameters()).device
    a, b = (
        torch.as_tensor(z, device=place).float().unsqueeze(1) / 255
        for z in (padded[None], headings)
    )
    return address(selector(a, b)[0].tolist())


def digest(path):
    with Path(path).open("rb") as fd:
        h = sha256()
        for block in iter(lambda: fd.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def restore(path, expected, model):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Model state has changed")
    model.load_state_dict(load(raw))
    return model.eval().requires_grad_(False)


def table_for(book, title):
    if not title:
        return None
    if callable(book):
        return book(title)
    page = book.lookup(title)
    if page is None:
        return None
    try:
        return volume.table(book, page)[0]
    except ValueError:
        return None


def visible(reply):
    """Encode the returned ink first. Transcription, if available, is a separate reading."""
    if reply is None:
        return {}
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    packet = Carrier.make(lexicon(), Folio((reply,)))
    if (reply,) != packet.ink.cells:
        raise ValueError("Returned glyph cannot be recovered")
    return {"answer.eqg": packet.payload, "answer.png": png(reply.original())}


@dataclass
class Answer:
    opening: visual_subject.Opening
    sheet: Sheet | None
    decision: Decision
    reply: Glyph | None

    @property
    def status(self):
        if self.opening.title is None:
            return "unread_title"
        if self.sheet is None:
            return "unavailable"
        if self.reply is None:
            return "layout"
        return "quoted"

    def assets(self):
        return visible(self.reply)


@dataclass
class Reader:
    subject: visual_subject.Locator
    alphabet: shape_names.Alphabet
    selector: glance.Glance

    @classmethod
    def load(cls, *, subject, alphabet, selector):
        m = restore(*subject, visual_subject.Locator())
        n = restore(*selector, glance.Glance())
        if digest(alphabet[0]) != alphabet[1]:
            raise ValueError("Alphabet has changed")
        return cls(m, shape_names.Alphabet.load(alphabet[0]), n)

    def dimensions(self):
        p = Counter(
            {
                k: sum(q.numel() for q in m.parameters())
                for k, m in (("subject", self.subject), ("selector", self.selector))
            }
        )
        a = self.alphabet
        return dict(
            networks=p,
            parameters=sum(p.values()),
            shapes=len(a.names),
            distinct=len(set(a.names)),
            cache_bytes=sum(z.nbytes for z in (a.keys, a.shapes, a.face)),
        )

    def locate(self, picture):
        return visual_subject.locate(self.subject, picture, self.alphabet)

    def answer(self, book, picture):
        opening = self.locate(picture)["interval"]
        table = table_for(book, opening.title)
        if table is None:
            return Answer(opening, None, Decision(), None)
        sheet = Sheet.print(table)
        d = find(self.selector, picture, sheet.picture)
        return Answer(opening, sheet, d, d.emit(sheet.channel))
