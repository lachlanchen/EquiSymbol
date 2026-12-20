"""Read a photographed request and write with an alphabet cut from one page.

Reading the title is a free generation. The subsequent letter inventory has
one stop and one address per distinct patch, with no hint about the requested
answer's length. The caller owns the shelf connection and the backbone lock.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from equisymbol.visible_reply import Carrier
from . import columns, network, prompt, volume


def read_page(book, title):
    """A spelling with a genuine end event is the only lookup key."""
    if not title.complete:
        return None, "incomplete_title"
    page = book.lookup(title.text)
    if page is None:
        return None, "title_absent"
    try:
        table, _ = volume.table(book, page)
        table.render()
    except ValueError:
        return None, "unprintable"
    return table, "opened"


def photograph(proc, table, *, labels=True):
    image, _ = table.render(labels=labels)
    return prompt.Plane.prepare(proc, image, prompt.PAGE)


def titles(trunk, proc, questions, update=None, *, before_feedback=None):
    queries = [columns.query(proc, q) for q in questions]
    return network.generate(
        trunk, queries, update, limit=columns.MAX_TITLE, before_feedback=before_feedback
    )


@dataclass(frozen=True)
class Reply:
    packet: Carrier
    actions: tuple[int, ...]
    logits: tuple[tuple[float, ...], ...]
    stop: str

    def __post_init__(self):
        if (
            not self.actions
            or len(self.actions) != len(self.logits)
            or self.stop not in ("stop", "cap")
            or self.stop == "cap"
            and len(self.actions) != columns.MAX_ROWS
            or self.stop == "stop"
            and self.actions[-1] != 0
            or len(self.packet.ink.cells) != sum(i > 0 for i in self.actions)
            or 0 in self.actions[: len(self.packet.ink.cells)]
            or any(
                not 0 <= i < len(z) or not all(map(math.isfinite, z))
                for i, z in zip(self.actions, self.logits, strict=True)
            )
        ):
            raise ValueError("Inconsistent page reply")

    def record(self):
        return dict(
            actions=self.actions,
            logits=self.logits,
            stop=self.stop,
            marks=[g.digest for g in self.packet.ink.cells],
            visible=self.packet.ink.fingerprint,
        )


class Pen:
    """An interceptable write/read step. The path never consults the labels."""

    def __init__(self, table):
        self.table = table
        self.marks = []
        self.actions = []
        self.scores = []
        self.closed = False

    def write(self, scores, *, intervene=None, before_feedback=None):
        if self.closed or len(self.actions) >= columns.MAX_ROWS:
            raise RuntimeError("No more writing on this page")
        proposal = self.table.select(scores)
        mark = proposal if intervene is None else intervene(len(self.actions), proposal)
        if before_feedback is not None:
            before_feedback(len(self.actions), mark)
        # A replacement outside the current alphabet cannot be fed as a number.
        action = self.table.receive(mark)
        if action:
            self.marks.append(mark)
        else:
            self.closed = True
        self.actions.append(action)
        self.scores.append(tuple(map(float, scores)))
        return action

    def finish(self):
        packet, recovered = self.table.transmit(self.marks)
        if recovered != tuple(i for i in self.actions if i):
            raise ArithmeticError("Downloaded ink changed the recurrent feedback")
        return Reply(
            packet,
            tuple(self.actions),
            tuple(self.scores),
            "stop" if self.closed else "cap",
        )


def score(trunk, codes, hidden):
    """Slice the same tied output weights for training and generation."""
    weight = trunk.language_model.embed_tokens.weight
    return F.linear(hidden, weight.index_select(0, codes)).float()


@torch.inference_mode()
def select(trunk, proc, jobs, update=None, *, before_feedback=None, intervene=None):
    """jobs contains (question plane, page plane, table) for each turn.

    Rows affect the network only through the two images, the length of the
    current legal alphabet, and readings from images the model has written.
    """
    jobs = list(jobs)
    if not jobs or trunk.training:
        raise ValueError("Use an evaluation model with pictured requests")
    queries = [columns.query(proc, q, page) for q, page, _ in jobs]
    pens = [Pen(table) for _, _, table in jobs]
    digits = columns.digits(proc.tokenizer)
    codes = torch.as_tensor(digits, device=trunk.device)
    step, _, _ = prompt.batch(trunk, queries, device=trunk.device, pad_left=True)
    cache = None
    with update.apply_to(trunk) if update is not None else nullcontext():
        for _ in range(columns.MAX_ROWS):
            out = trunk(**step, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            logits = score(trunk, codes, out.last_hidden_state[:, -1]).cpu().numpy()
            values = []
            for i, (pen, z) in enumerate(zip(pens, logits, strict=True)):
                if pen.closed:
                    values.append(prompt.PAD)
                    continue
                got = pen.write(
                    z[: 1 + len(pen.table.rows)],
                    intervene=None
                    if intervene is None
                    else lambda t, g, i=i: intervene(i, t, g),
                    before_feedback=None
                    if before_feedback is None
                    else lambda t, g, i=i: before_feedback(i, t, g),
                )
                values.append(digits[got])
            if all(p.closed for p in pens):
                break
            step = network.next_input(
                step["attention_mask"],
                step["position_ids"],
                torch.as_tensor(values, device=trunk.device).unsqueeze(-1),
            )
            del out
    return [p.finish() for p in pens]
