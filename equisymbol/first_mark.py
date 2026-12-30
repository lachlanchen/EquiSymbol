"""Share a visible onset between an arbitrary strip predictor and a glyph law.

A mark address always names a physical cell. The partner's tokenizer can group
several cells into a single action. No tokenizer sees the original transcript
of a photographed page.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import torch
from radial.stream_folio import Folio

START, END, PAD = 151644, 151645, 151643
UNKNOWN = "\ufffc"
LIMIT = 192
INSTRUCTION = (
    "Read the story and give the shortest complete answer supported by it. "
    "Use the story's wording when possible. Write only the answer, without a label or explanation."
)


def group(action, space, size):
    """Disjoint classes. Use the otherwise unused space class for residuals."""
    if not action:
        return 0
    if action[0] != space:
        return action[0]
    if len(action) == 1 or action[1] == space:
        return space
    return size + action[1]


def compile_actions(words, letters):
    if (
        len(set(letters)) != len(letters)
        or " " not in letters
        or not all(len(c) == 1 for c in letters)
    ):
        raise ValueError("Expected one visible name per shape")
    address = {s: i + 1 for i, s in enumerate(letters)}
    actions = {}
    for i, raw in enumerate(words):
        if i >= PAD:
            raise ValueError("Overlapping control IDs")
        try:
            codes = tuple(address[c] for c in raw.decode("utf-8", "strict"))
        except (KeyError, UnicodeError):
            continue
        if codes:
            actions[i] = codes
    actions[END] = ()
    if len(actions) < 2 or len(set(actions.values())) != len(actions):
        raise ValueError("Empty or duplicate physical actions")
    return actions


class Strips:
    """Compile once from a verified visual alphabet and literal byte merges."""

    def __init__(self, carrier, partner):
        if carrier.corrections or carrier.unidentified:
            raise ValueError("Ambiguous visual alphabet")
        self.cells = (None, *carrier.ink.strip_labels().cells)
        self.letters = tuple(carrier.characters)
        self.partner = partner
        self.size = len(self.cells)
        if self.size != len(self.letters) + 1:
            raise ValueError("Shape count mismatch")
        self.space = 1 + self.letters.index(" ")
        self.actions = compile_actions(partner.words, self.letters)
        self.ids = tuple(self.actions)
        self.starts = tuple(
            group(t, self.space, self.size) for t in self.actions.values()
        )
        self.index = {t: i for i, t in enumerate(self.ids)}
        self.digest = sha256(
            json.dumps(list(self.actions.items()), separators=(",", ":")).encode()
        ).hexdigest()

    def prompt(self, story, question):
        encode = self.partner.encode
        # Separate role IDs from literal user input, even for control-shaped text.
        body = (
            "user\n"
            + INSTRUCTION
            + "\n\nStory:\n"
            + story
            + "\n\nQuestion:\n"
            + question
        )
        return (START, *encode(body), END, *encode("\n"), START, *encode("assistant\n"))

    def target(self, text):
        ids = self.partner.encode(text)
        if not all(i in self.actions for i in ids):
            # A merge can split a UTF-8 sequence. Use the shortest admissible
            # spelling on a whole-mark lattice. Prefer smaller IDs in ties.
            best = {len(text): ()}
            for i in reversed(range(len(text))):
                ways = []
                for j in range(i + 1, len(text) + 1):
                    if j not in best:
                        continue
                    k = self.partner.lookup.get(text[i:j].encode())
                    if k in self.actions:
                        ways.append((k, *best[j]))
                if ways:
                    best[i] = min(ways, key=lambda x: (len(x), x))
            if 0 not in best:
                raise ValueError("No lossless segmentation")
            ids = best[0]
        return (*ids, END)

    def cells_for(self, ids):
        codes = []
        for k in ids:
            if k == END:
                break
            codes.extend(self.actions[k])
        if not codes:
            return None
        if len(codes) > LIMIT:
            raise ValueError("Answer exceeds physical budget")
        return Folio(tuple(self.cells[i] for i in codes))

    def project(self, reading, joint):
        if reading.size != self.size or tuple(reading.bank[: self.size]) != self.cells:
            raise ValueError("The drawing dictionaries differ")
        # This is the only route from the visual page to the inherited LM.
        table = (
            None,
            *self.letters,
            *(joint.known(g) or UNKNOWN for g in reading.bank[self.size :]),
        )
        row = reading.x[0].tolist()
        edge = row.index(0)
        if not 0 < edge < len(row) - 1 or row.count(0) != 1:
            raise ValueError("Expected question, gap and story")

        def spell(part):
            return "".join(table[i] for i in part)

        return self.prompt(spell(row[edge + 1 :]), spell(row[:edge])), sum(
            table[i] == UNKNOWN for i in row
        )


@dataclass
class Lift:
    base: torch.Tensor
    visual: torch.Tensor
    mixture: torch.Tensor
    remainder: torch.Tensor


class Distribution:
    """A common set of admissible action IDs for all three predictions."""

    def __init__(self, book, device):
        self.size, self.space = book.size, book.space
        self.ids = torch.tensor(book.ids, dtype=torch.long, device=device)
        self.keys = torch.tensor(book.starts, dtype=torch.long, device=device)
        self.support = torch.zeros(2 * self.size, dtype=torch.bool, device=device)
        self.support[self.keys] = True
        self.support[self.space] = False
        self.support[self.size + self.space] = False
        self.support[self.size] = False

    def combine(self, logits, marks, after, logs):
        # The segment maxima are essential. A class that underflows in the
        # global softmax may still carry the winning visual evidence.
        q = logits.double().log_softmax(-1)
        c = self.keys.expand_as(q)
        shape = (len(q), 2 * self.size)
        high = q.new_full(shape, -torch.inf).scatter_reduce_(1, c, q, "amax")
        rel = q - high.gather(1, c)
        z = q.new_zeros(shape).scatter_add_(1, c, rel.exp())
        conditional = rel - z.gather(1, c).log()
        # 'marks' and 'after' also include all source-only symbols. The second
        # distribution is conditioned on actually writing one space.
        if marks.shape != after.shape or marks.size(1) < self.size:
            raise ValueError("Invalid drawing distribution")
        a, b = marks.double(), after.double()
        a = a / a.sum(1, keepdim=True)
        b = b / b.sum(1, keepdim=True)
        space = a[:, self.space : self.space + 1]
        more = b * space
        v = torch.cat((a[:, : self.size], more[:, : self.size]), 1)
        # Sum unassigned atoms positively. Never compute a small reserve as
        # 1 - sum(v): that loses a genuine path in finite precision.
        v[:, self.space] = 0
        rem = (
            a[:, self.size :].sum(1)
            + more[:, self.size :].sum(1)
            + v.masked_fill(self.support, 0).sum(1)
        )
        guided = v.masked_fill(~self.support, 0).gather(1, c)
        lifted = torch.logaddexp(q + rem.log()[:, None], conditional + guided.log())
        # Each column of logs accumulates a whole expert's path probability.
        weights = logs.double().log_softmax(-1)
        out = torch.logaddexp(q + weights[:, 0:1], lifted + weights[:, 1:2])
        return Lift(q, lifted, out, rem)
