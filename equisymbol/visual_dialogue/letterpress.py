"""Choose a visible row, then return its ink as a line or as individual glyphs.

The printer has access to the anonymous typesetting of a page. Reading the
letters, if possible, happens after the run has been emitted and read back.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from collections.abc import Sequence
import math

from PIL import Image, ImageChops
import torch
from torch import nn

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from . import ink, volume, library, network, inline, prompt, columns


# The repertoire is independent of which answers this reader will give.
RANGES = (
    (32, 126),
    (0xA1, 0x2FF),
    (0x370, 0x3FF),
    (0x1E00, 0x1EFF),
    (0x2000, 0x206F),
    (0x3000, 0x303F),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xFF01, 0xFFEF),
)


def repertoire():
    for lo, hi in RANGES:
        for i in range(lo, hi + 1):
            c = chr(i)
            if c.isprintable() and (i == 32 or not c.isspace()):
                yield c


@lru_cache(maxsize=1)
def alphabet():
    atlas = defaultdict(list)
    for c in repertoire():
        try:
            g = ink.letter(c)
        except ValueError:
            continue
        atlas[g.digest].append(c)
    return {k: tuple(v) for k, v in atlas.items()}


def letter(g, atlas):
    # Index by digest, require uniqueness and full equality.
    chars = atlas.get(g.digest, ())
    if len(chars) == 1 and g == ink.letter(chars[0]):
        return chars[0]
    return None


def read(line, atlas=None):
    bank = alphabet() if atlas is None else atlas
    return tuple(letter(g, bank) for g in line.cells)


def crop(stream):
    page = ink.compose(stream, volume.WIDTH)
    box = ImageChops.difference(page, Image.new("RGB", page.size, "white")).getbbox()
    if box is None:
        raise ValueError("Empty type")
    return Glyph.from_image(page.crop(box))


@dataclass(frozen=True)
class Tray:
    """The emission operator receives no field names or original strings."""

    images: tuple[Glyph, ...]
    types: tuple[Folio | None, ...]

    def __post_init__(self):
        if not 1 <= len(self.images) == len(self.types) <= 9 or len(
            set(self.images)
        ) != len(self.images):
            raise ValueError("Use one to nine distinct row pictures")
        seen = {Folio((g,)) for g in self.images}
        if any(g.anonymous() != g for g in self.images):
            raise ValueError("Named picture")
        for g, line in zip(self.images, self.types, strict=True):
            if line is None:
                continue
            if (
                not len(line)
                or line != line.strip_labels()
                or line in seen
                or crop(line) != g
            ):
                raise ValueError("Unverified or ambiguous source run")
            seen.add(line)

    @classmethod
    def print(cls, table):
        pictures = tuple(r.ink for r in table.rows)
        runs = tuple(
            ink.typeset(r.reading).strip_labels() if r.reading is not None else None
            for r in table.rows
        )
        whole = {Folio((g,)) for g in pictures}
        return cls(
            pictures,
            tuple(
                line if line not in whole and runs.count(line) == 1 else None
                for line in runs
            ),
        )

    def emit(self, row, editable=False):
        if row == 0 and not editable:
            return Folio(())
        if 1 <= row <= len(self.images):
            if not editable:
                return Folio((self.images[row - 1],))
            line = self.types[row - 1]
            if line is not None:
                return line
        raise ValueError("Illegal return")

    def receive(self, run):
        if not len(run):
            return 0, False
        if len(run) == 1 and run.cells[0] in self.images:
            return 1 + self.images.index(run.cells[0]), False
        if run in self.types:
            return 1 + self.types.index(run), True
        raise ValueError("The returned run is not on this page")


def winner(tray, scores: Sequence[float], gate: float):
    if len(scores) != len(tray.images) + 1 or not all(
        math.isfinite(v) for v in (*scores, gate)
    ):
        raise ValueError("Invalid row probabilities")
    row = max(range(len(scores)), key=scores.__getitem__)
    editable = bool(row and tray.types[row - 1] is not None and gate > 0)
    return row, editable


@dataclass(frozen=True)
class Reply:
    packet: Carrier
    actions: tuple[tuple[int, bool], ...]
    lengths: tuple[int, ...]
    stop: str
    scores: tuple

    def inspect(self, tray, atlas=None):
        offset = 0
        parts = []
        outputs = self.packet.ink.cells
        if not self.actions or (self.actions[-1][0] == 0) != (self.stop == "stop"):
            raise ValueError("Bad stop")
        for i, (action, n, (logits, gate)) in enumerate(
            zip(self.actions, self.lengths, self.scores, strict=True)
        ):
            run = Folio(outputs[offset : offset + n])
            if (
                n < 0
                or len(run) != n
                or tray.receive(run) != action
                or winner(tray, logits, gate) != action
            ):
                raise ValueError("Inconsistent return")
            row, editable = action
            if not row:
                if i + 1 != len(self.actions):
                    raise ValueError("Action after stop")
                break
            offset += n
            if editable:
                chars = read(run, atlas)
                text = "".join(chars) if None not in chars else None
                parts.append(dict(address=row, count=n, letters=chars, text=text))
            else:
                parts.append(dict(address=row, count=n, mark=run.cells[0].digest))
        if offset != len(outputs):
            raise ValueError("Trailing marks")
        return parts


class Pen:
    def __init__(self, tray):
        self.tray = tray
        self.scores = []
        self.runs = []
        self.actions = []
        self.closed = False

    def write(self, logits, gate, *, before_feedback=None):
        if self.closed:
            raise ValueError("Already stopped")
        row, editable = winner(self.tray, logits, gate)
        run = self.tray.emit(row, editable)
        if before_feedback is not None:
            before_feedback(len(self.actions), run)
        decoded = self.tray.receive(run)
        if decoded != (row, editable):
            raise ValueError("Non-invertible feedback")
        self.scores.append((tuple(float(x) for x in logits), float(gate)))
        self.actions.append(decoded)
        self.runs.append(run)
        self.closed = not decoded[0]
        return decoded[0]

    def finish(self):
        packet = Carrier.make(
            lexicon(), Folio(tuple(g for run in self.runs for g in run.cells))
        )
        return Reply(
            packet,
            tuple(self.actions),
            tuple(map(len, self.runs)),
            "stop" if self.closed else "cap",
            tuple(self.scores),
        )


class Writer(nn.Module):
    def __init__(self, trunk, *, blocks=network.BLOCKS, rank=network.RANK):
        super().__init__()
        self.update = network.Update(trunk, blocks=blocks, rank=rank)
        self.switch = inline.Switch(trunk.language_model.embed_tokens.weight.shape[1])

    def active(self, trunk):
        return self.update.apply_to(trunk)


@torch.inference_mode()
def generate(trunk, proc, writer, jobs, *, before_feedback=None):
    """Each input consists of two planes and an anonymous optical tray."""
    jobs = list(jobs)
    if not jobs or trunk.training:
        raise ValueError("Use an evaluation model and a pictured question")
    queries = [columns.query(proc, q, page) for q, page, _ in jobs]
    pens = [Pen(tray) for _, _, tray in jobs]
    digits = columns.digits(proc.tokenizer)
    codes = torch.as_tensor(digits, device=trunk.device)
    step, _, _ = prompt.batch(trunk, queries, device=trunk.device, pad_left=True)
    cache = None
    with writer.active(trunk):
        for _ in range(columns.MAX_ROWS):
            out = trunk(**step, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            h = out.last_hidden_state[:, -1]
            z = torch.cat(
                (library.score(trunk, codes, h), writer.switch(h)[:, None]), dim=1
            ).tolist()
            values = []
            for i, (pen, vec) in enumerate(zip(pens, z, strict=True)):
                if pen.closed:
                    values.append(prompt.PAD)
                    continue
                result = pen.write(
                    vec[: 1 + len(pen.tray.images)],
                    vec[-1],
                    before_feedback=None
                    if before_feedback is None
                    else lambda j, g, i=i: before_feedback(i, j, g),
                )
                values.append(digits[result])
            if all(p.closed for p in pens):
                break
            step = network.next_input(
                step["attention_mask"],
                step["position_ids"],
                torch.as_tensor(values, device=trunk.device).unsqueeze(-1),
            )
            del out, h
    return [p.finish() for p in pens]
