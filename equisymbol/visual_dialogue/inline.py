"""Read and write ordinary type and exact pictures within a single response.

Only a decoded physical observation, including its boundary, can advance the
writer. The transformer receives no raster bank indices outside its vocabulary.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from . import network, prompt, columns, surface

ARMS = ("split", "flat")
LIMIT = 96
N = 9
INSTRUCTION = (
    "The first picture is a numbered reference page. Read the request in the second picture. "
    "Write the requested items in order, using the original pictures when asked for images "
    "and the exact wording in ordinary text when asked to type. "
    "Do not add labels, commentary or separators between items."
)


def query(proc, question, page):
    planes = (page, question)
    script = prompt.script(
        proc.tokenizer, [None, None, INSTRUCTION], [p.length for p in planes]
    )
    return prompt.Prompt(script, planes)


@dataclass(frozen=True)
class Ports:
    digits: tuple[int, ...]
    pictures: tuple[int, ...]
    unused: tuple[int, ...]

    @classmethod
    def bind(cls, words):
        # RFC 3629. All other rows are unchanged, including leading and
        # continuation bytes of split characters.
        octets = (192, 193, *range(245, 256))
        excluded = {b: i for i, b in enumerate(words) if any(x in octets for x in b)}
        if len(excluded) != len(octets) or set(excluded) != {
            bytes([x]) for x in octets
        }:
            raise ValueError("Cannot reserve nine singleton inputs in this vocabulary")
        address = {b: i for i, b in enumerate(words)}
        if len(address) != len(words):
            raise ValueError("Ambiguous word addresses")
        digits = tuple(address[str(x).encode()] for x in range(1, N + 1))
        rare = tuple(excluded[bytes([x])] for x in octets)
        return cls(digits, rare[2 : 2 + N], rare)

    def check(self, proc):
        if self.digits != tuple(columns.digits(proc.tokenizer)[1:]):
            raise ValueError("Different numbering convention")

    def feedback(self, bank, stroke):
        value = bank.receive(stroke)
        if value >= bank.index.joint.start:
            j = value - bank.index.joint.start
            if stroke.boundary != "picture" or j >= len(bank.images):
                raise ValueError("Foreign picture")
            return self.pictures[j]
        if value in self.unused:
            raise ValueError("Illegal UTF-8 feedback")
        return value

    @contextmanager
    def entered(self, trunk):
        # Add a digit only at a reserved position. The original input
        # embedding remains present as a tag, distinguishing type and ink.
        layer = trunk.language_model.embed_tokens
        cache = torch.as_tensor(self.pictures, device=layer.weight.device)
        labels = layer.weight.index_select(
            0, torch.as_tensor(self.digits, device=layer.weight.device)
        )

        def add(module, inputs, output):
            loc = inputs[0][..., None].eq(cache)
            indicator = loc.any(-1, keepdim=True)
            delta = F.embedding(loc.int().argmax(-1), labels)
            return torch.where(indicator, output + delta, output)

        handle = layer.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()


@lru_cache(maxsize=1)
def ports():
    return Ports.bind(surface.partner().joint.alphabet.words)


def scores(raw, u, n, law, ids):
    """Float32 log weights for one joint softmax. Clone before overwriting."""
    if (
        raw.ndim != 2
        or not raw.is_floating_point()
        or raw.shape[1] < surface.STOPS[-1] + 1
    ):
        raise ValueError("Require all content and termination scores")
    if u.shape != (len(raw),) or n.shape != (len(raw),) or law not in ARMS:
        raise ValueError("Require one offset and a page length per state")
    z = raw[:, : surface.STOPS[-1] + 1].float().clone()
    z[:, surface.CONTENT : surface.STOPS[-1] + 1] = float("-inf")
    z[:, surface.STOPS] = raw[:, surface.STOPS].float()
    z[:, ids.unused] = float("-inf")
    legal = torch.arange(N, device=n.device)[None, :] < n[:, None]
    numeric = raw[:, ids.digits].float()
    bias = u.float()[:, None]
    if law == "split":
        z[:, ids.digits] = torch.where(legal, numeric + F.logsigmoid(-bias), numeric)
        photo = numeric + F.logsigmoid(bias)
    else:
        photo = numeric + bias
    z[:, ids.pictures] = photo.masked_fill(~legal, -torch.inf)
    return z


class Switch(nn.Module):
    """The only new parameters are the direction and a single intercept."""

    def __init__(self, width=2048):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, width, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, x):
        return F.linear(x.float(), self.weight, self.bias).squeeze(-1)


class Writer(nn.Module):
    def __init__(
        self, trunk, law, *, blocks=network.BLOCKS, rank=network.RANK, ids=None
    ):
        super().__init__()
        if law not in ARMS:
            raise ValueError(law)
        self.law = law
        self.ids = ids or ports()
        self.update = network.Update(trunk, blocks=blocks, rank=rank)
        self.switch = Switch(trunk.language_model.embed_tokens.weight.shape[1])

    def readout(self, trunk, hidden, n):
        return scores(
            network.projector(trunk, hidden), self.switch(hidden), n, self.law, self.ids
        )

    @contextmanager
    def active(self, trunk):
        with self.ids.entered(trunk), self.update.apply_to(trunk):
            yield


@dataclass(frozen=True)
class Mixed:
    path: tuple[surface.Stroke, ...]
    feedback: tuple[int, ...]
    packet: Carrier
    parts: tuple[dict, ...]
    stop: str

    @property
    def raw(self):
        return Folio(tuple(g for s in self.path for g in s.surface.cells))

    @property
    def valid(self):
        return self.stop in ("stop", "close") and all(
            p.get("text", "") is not None for p in self.parts
        )

    def record(self):
        return dict(
            parts=self.parts,
            feedback=self.feedback,
            raw=self.raw.fingerprint,
            visible=self.packet.ink.fingerprint,
            stop=self.stop,
            valid=self.valid,
            boundaries=[(s.boundary, len(s.surface), s.ties) for s in self.path],
        )


def collect(bank, steps):
    # Flush the byte buffer at picture boundaries. A picture can itself
    # coincide with a canonical glyph. Preserve that selection in the ledger.
    spelling = bank.index.joint.alphabet.spelling
    runs = []
    buf = bytearray()

    def flush():
        if not buf:
            return
        try:
            text = buf.decode()
        except UnicodeDecodeError:
            text = None
        runs.append(
            dict(text=text, bytes=buf.hex(), cells=len(spelling.render(bytes(buf))))
        )
        buf.clear()

    for item in steps:
        if item.boundary == "word":
            buf.extend(spelling.bytes(item.surface))
        else:
            flush()
            if item.boundary == "picture":
                runs.append(dict(mark=item.surface.cells[0].digest, cells=1))
    flush()
    return tuple(runs)


class Pen:
    def __init__(self, table, *, index=None, ids=None):
        self.index = index or surface.partner()
        self.ids = ids or ports()
        if not 1 <= len(table.rows) <= N:
            raise ValueError("Bad page size")
        self.bank = self.index.book(Folio(tuple(r.ink for r in table.rows)))
        self.lex = surface.Surface(self.index)
        self.closed = False
        self.path = []
        self.feedback = []

    def propose(self, weights, intervene=None):
        z = np.array(weights, dtype=np.float32, copy=True)
        if z.shape != (self.index.stops[-1] + 1,):
            raise ValueError("Unexpected score width")
        m = len(self.bank.images)
        local = z[list(self.ids.pictures[:m])]
        z[list(self.ids.unused)] = -np.inf
        # Lexical aliases and picture boundaries have distinct actions. Even
        # if their marks coincide the terminal event determines feedback.
        dense = np.concatenate(
            (z[: self.index.joint.static], z[list(self.index.stops)], local)
        )
        bound = dense.max()
        if not math.isfinite(bound):
            raise ValueError("No finite mode")
        ties = int((dense == bound).sum())
        if ties > 1 or intervene is not None:
            path = self.bank.walk(dense, "path", intervene)
            return surface.Stroke(path.surface, path.boundary, ties)
        if local.max() == bound:
            event = self.bank.roots[-m:][local == bound].item()
            return surface.Stroke(Folio((self.bank.edge(event).cell,)), "picture", 1)
        return self.lex.propose(z)

    def step(self, z, *, before_feedback=None, intervene=None):
        if self.closed or len(self.path) >= LIMIT:
            raise ValueError("Closed reply")
        event = self.propose(z, intervene)
        if before_feedback is not None:
            before_feedback(len(self.path), event)
        code = self.ids.feedback(self.bank, event)
        self.feedback.append(code)
        self.path.append(event)
        self.closed = code in self.index.stops
        return code

    def finish(self):
        if not self.path:
            raise ValueError("No decisions")
        parts = collect(self.bank, self.path)
        visible = Carrier.make(lexicon(), self.bank.render(self.path))
        if sum(p["cells"] for p in parts) != len(visible.ink.cells):
            raise ArithmeticError("Picture boundary lost in transport")
        return Mixed(
            tuple(self.path),
            tuple(self.feedback),
            visible,
            parts,
            self.path[-1].boundary if self.closed else "cap",
        )


@torch.inference_mode()
def generate(
    trunk, proc, writer, jobs, *, limit=LIMIT, before_feedback=None, intervene=None
):
    jobs = list(jobs)
    if not jobs or not 1 <= limit <= LIMIT or trunk.training or writer.training:
        raise ValueError("Use an evaluation model and at least one page")
    writer.ids.check(proc)
    pens = [Pen(table, ids=writer.ids) for _, _, table in jobs]
    batch = [query(proc, q, page) for q, page, _ in jobs]
    args, _, _ = prompt.batch(trunk, batch, device=trunk.device, pad_left=True)
    n = torch.as_tensor([len(p.bank.images) for p in pens], device=trunk.device)
    cache = None
    with writer.active(trunk):
        for t in range(limit):
            out = trunk(**args, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            z = writer.readout(trunk, out.last_hidden_state[:, -1], n).cpu().numpy()
            values = []
            for i, (p, s) in enumerate(zip(pens, z, strict=True)):
                if p.closed:
                    values.append(prompt.PAD)
                else:
                    values.append(
                        p.step(
                            s,
                            before_feedback=None
                            if before_feedback is None
                            else lambda j, event, i=i: before_feedback(i, j, event),
                            intervene=None
                            if intervene is None
                            else lambda prefix, menu, i=i: intervene(
                                i, t, prefix, menu
                            ),
                        )
                    )
            if all(p.closed for p in pens):
                break
            args = network.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.as_tensor(values, device=trunk.device)[:, None],
            )
            del out
    return [p.finish() for p in pens]
