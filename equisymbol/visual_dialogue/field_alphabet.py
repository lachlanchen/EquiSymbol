"""A learned decision can quote a whole picture or the stream used to print it.

The neural inputs are the photographed page and question and a mask of available
resolutions. The motor, separate from the model, is allowed to consult the
originals for an address. Feedback uses the emitted packet, including boundaries
between decisions. No generated field name, title string or slot in a transcript
is used as a substitute for a packet.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from . import volume, reading, inline, page_alphabet as frame, prompt, network

MODES = ("fixed", "ink")
N = inline.N
END = 2 * N
CAP = 10
SCALE = 0.75
EPS = 2e-5


def characters(slot):
    """Turn a materialised source sequence back into exactly the printed row."""
    if slot.reading is None:
        return None
    try:
        line = reading.spelled(slot.reading)
        text = reading.channel(line).spelling()
        if text != slot.reading or Glyph.from_image(volume.strip(text)) != slot.ink:
            return None
    except (UnicodeError, ValueError):
        return None
    return line


def identify(lines):
    # Do not choose between two equally valid fine addresses. An original
    # cannot be withdrawn to make room for a colliding new representation.
    if len(lines) != END or any(v is not None and not len(v) for v in lines):
        raise ValueError("Need a finite bank of nonempty quotations")
    occurrences = {}
    for j, v in enumerate(lines):
        if v is not None:
            occurrences.setdefault(v.fingerprint, []).append(j)
    keep = list(lines)
    for js in occurrences.values():
        if len(js) > 1:
            if sum(j < N for j in js) > 1:
                raise ValueError("Ambiguous original images")
            for j in js:
                if j >= N:
                    keep[j] = None
    return tuple(keep)


@dataclass(frozen=True)
class Bank:
    lines: tuple
    count: int
    sources: int

    @classmethod
    def open(cls, page):
        count = len(page.rows)
        if not 1 <= count <= N:
            raise ValueError("The page must contain one to nine original patches")
        pad = [None] * (N - count)
        raw = [Folio((r.ink.anonymous(),)) for r in page.rows] + pad
        fine = [characters(r) for r in page.rows] + pad
        sources = sum(r.reading is not None for r in page.rows)
        return cls(identify(raw + fine), count, sources)

    @property
    def available(self):
        return tuple(v is not None for v in self.lines) + (True,)

    def action(self, j):
        if j == END:
            return Folio(())
        if not isinstance(j, int) or not 0 <= j < END or self.lines[j] is None:
            raise ValueError("Unavailable action")
        return self.lines[j]

    def receive(self, packet):
        # Caller supplies the self-contained visible bytes only.
        answer = reading.opaque(packet)
        if not len(answer):
            return END, answer
        hits = [
            i
            for i, line in enumerate(self.lines)
            if line is not None and line == answer
        ]
        if len(hits) != 1:
            raise ValueError("Unknown or ambiguous quotation")
        return hits[0], answer

    def transfer(self, j):
        payload = Carrier.make(lexicon(), self.action(j)).payload
        got, shown = self.receive(payload)
        if got != j:
            raise ArithmeticError("A quotation changed at the display boundary")
        return got, shown, payload


def gram_error(z):
    if not np.isfinite(z).all() or len(z) == 0:
        raise ValueError("Bad directions")
    return float(abs(z @ z.T - (np.eye(len(z)) - 1 / len(z))).max())


def normal(u, v, pole):
    """One common direction outside the address and page contrast spaces."""

    def remove(a):
        for _ in range(2):
            a = a - (a @ u.T) @ u - (a @ v.T) @ v
        return a

    y = remove(np.asarray(pole, np.float64))
    if np.linalg.norm(y) <= 1e-8:
        # The column of least leverage leaves the largest squared residual.
        j = int(np.argmin((u * u + v * v).sum(0)))
        a = np.zeros(u.shape[1])
        a[j] = 1.0
        y = remove(a)
    m = np.linalg.norm(y)
    if m <= 1e-8 or not np.isfinite(m):
        raise ValueError("No room for a resolution direction")
    return y / m


def lift(u, v, pole):
    """First n rows are originals. Last n rows are expansions."""
    if u.shape != v.shape or len(pole) != u.shape[1] or u.shape[1] < 2 * len(u) - 1:
        raise ValueError("Wrong pair of frames")
    common = normal(u, v, pole)
    w = v + common / sqrt(len(v))
    z = np.concatenate([u + w, u - w], 0) / sqrt(2)
    if gram_error(z) > EPS:
        raise ValueError("Code is not regular")
    return z


class Frame:
    """Both choices use only fixed output rows and visual page states."""

    def __init__(self, writer, head):
        self.bases = writer.frame.bases
        self.pole = head.weight[prompt.END].detach().cpu().double().numpy()
        # Nine positions in a constant portion of the pretrained output map.
        fixed = head.weight[32 : 32 + N].detach().cpu().double().numpy()
        self.still = {}
        for n, u in self.bases.items():
            v = frame.polar(fixed[:n] - (fixed[:n] @ u.T) @ u)
            if v is None:
                raise ValueError("Degenerate control directions")
            self.still[n] = lift(u, v, self.pole)

    def make(self, page, counts, mode, *, shift=False):
        if mode not in MODES or shift and mode != "ink":
            raise ValueError("Unregistered frame")
        raw = page.detach().cpu().numpy()
        fallback = []
        rows = []
        for n, x in zip(counts, raw, strict=True):
            u = self.bases[n]
            lost = False
            z = self.still[n]
            if mode == "ink":
                # Reverse the old (U+V)/sqrt(2) projection. If that measurement
                # itself reverted to U, the Gram check rejects its contrast.
                v = sqrt(2) * x[:n].astype(np.float64) - u
                if shift:
                    v = np.roll(v, 1, axis=0)
                try:
                    z = lift(u, v, self.pole)
                except ValueError:
                    lost = True
            tmp = np.zeros((END, x.shape[-1]), np.float32)
            tmp[:n], tmp[N : N + n] = z[:n], z[n:]
            rows.append(tmp)
            fallback.append(lost)
        return torch.as_tensor(np.array(rows), device=page.device), fallback


def enter(states, pos, starts, paths, codes):
    """Teacher or replay. Wholly discard the old response, including its positions."""
    if (
        len(states) != len(starts)
        or len(paths) != len(starts)
        or pos.shape != (4, *states.shape[:2])
    ):
        raise ValueError("Missing or disordered batch")
    width = max(j + len(p) for j, p in zip(starts, paths, strict=True))
    width = (width + 7) // 8 * 8
    x = states.new_zeros((len(starts), width, states.shape[-1]))
    t = pos.new_zeros((4, len(starts), width))
    for i, (q, h) in enumerate(zip(starts, paths, strict=True)):
        if (
            not 0 < q <= states.shape[1]
            or len(h) >= CAP
            or any(not 0 <= j < END for j in h)
        ):
            raise ValueError("Wrong prefix boundary")
        x[i, :q] = states[i, :q]
        t[:, i, :q] = pos[:, i, :q]
        if h:
            last = states[i, q - 1].float()
            delta = codes[i, list(h)] * (SCALE * torch.linalg.vector_norm(last))
            x[i, q : q + len(h)] = (last + delta).to(states.dtype)
            t[:, i, q : q + len(h)] = t[:, i, q - 1 : q] + torch.arange(
                1, len(h) + 1, device=t.device
            )
    return x, t


def logits(head, writer, hidden, codes, available):
    """No copies of labels or metadata in the state. A separate end competes."""
    if codes.shape != (len(hidden), END, hidden.shape[-1]) or available.shape != (
        len(hidden),
        END + 1,
    ):
        raise ValueError("Incompatible masks")
    subset = head.weight[list(writer.ids.digits) + [prompt.END]]
    ordinary = F.linear(hidden.float(), subset.float())
    gate = writer.switch(hidden)
    key = writer.send(writer.read(hidden.float()))
    residual = torch.bmm(codes, key[:, :, None]).squeeze(-1)
    digits = ordinary[:, :N]
    scores = torch.cat(
        (digits + F.logsigmoid(gate[:, None]), digits + F.logsigmoid(-gate[:, None])), 1
    )
    out = torch.cat((scores + residual, ordinary[:, N:]), 1)
    return out.masked_fill(~available, -torch.inf)


@dataclass(frozen=True)
class Reply:
    packet: Carrier
    status: str
    records: tuple
    fallback: bool


@torch.inference_mode()
def start(net, proc, table, page, question, alphabet):
    item = inline.query(proc, question, page)
    im, boxes = table.render()
    geo = frame.Geometry(
        item.ids.index(prompt.IMAGE_ID), frame.weights(im.size, boxes, page.grid)
    )
    dev = net.lm_head.weight.device
    args, lens, _ = prompt.batch(net.model, [item], device=dev, pad_to=8)
    states = network.encode(net.model, args)
    pg, miss = alphabet.build(states, [geo], "page")
    return states, args["position_ids"], lens, pg, bool(miss[0])


@torch.inference_mode()
def generate(
    net,
    writer,
    params,
    bank,
    reading_state,
    mode,
    *,
    shift=False,
    limit=CAP,
    before_feedback=None,
):
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= CAP:
        raise ValueError("Choose one through ten decisions")
    states, pos, lens, page, miss = reading_state
    codes, failed = params.make(page, [bank.count], mode, shift=shift)
    mask = torch.tensor([bank.available], device=states.device, dtype=torch.bool)
    indices = []
    records = []
    visible = []
    reason = "cap"
    with writer.update.apply_to(net.model):
        for step in range(limit):
            x, clock = enter(states, pos, lens, [indices], codes)
            seq = network.complete(net.model, x, clock)
            h = seq[:, lens[0] - 1 + step]
            values = logits(net.lm_head, writer, h, codes, mask)[0]
            legal = values[mask[0]]
            if not torch.isfinite(legal).all():
                raise ArithmeticError("Unstable quotation score")
            q = int(values.argmax().item())
            j, line, payload = bank.transfer(q)
            if before_feedback is not None:
                before_feedback(step, line)
            v = torch.log_softmax(values, 0)
            records.append(
                dict(
                    action=j,
                    packet=sha256(payload).hexdigest(),
                    surface=line.fingerprint,
                    count=len(line),
                    log_p=float(v[j]),
                    scores=[
                        a if ok else None
                        for a, ok in zip(values.tolist(), bank.available, strict=True)
                    ],
                )
            )
            if j == END:
                reason = "end"
                break
            indices.append(j)
            visible.extend(line.cells)
    stream = Folio(tuple(visible))
    packet = Carrier.make(lexicon(), stream)
    if reading.opaque(packet.payload) != stream:
        raise ArithmeticError("A boundary was lost on flattening")
    return Reply(
        packet, reason, tuple(records), bool(failed[0] or (miss and mode == "ink"))
    )
