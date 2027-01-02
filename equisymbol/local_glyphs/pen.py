"""Decode by emitting visible groups. Both layers are observed on every step."""

from dataclasses import dataclass
import torch
from radial.stream_folio import Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.following_ink.runs import ALPHABET
from equisymbol.following_ink.write import prefills, append
from equisymbol.ink_translation import addresses as a
from .message import feedback
from .simplex import Active


@dataclass(frozen=True)
class Answer:
    packet: bytes | None
    stop: str
    actions: tuple
    lengths: tuple
    proposed: tuple

    def matches(self, message, ink):
        return message.reopen(ink, self.packet, self.lengths) == self.actions


def aliases(ink, batch):
    """A non-English fixed glyph may also be a temporary single mark."""
    for row, message in enumerate(batch):
        for k, obj in enumerate(message.objects):
            if len(obj) == 1 and obj.original == obj.reading:
                j = ink.inverse.get(a.pixels(obj.reading.cells[0]))
                if j is not None:
                    yield row, j - 1, ALPHABET + k - 1


def merge(prob, shared):
    if not shared:
        return prob
    prob = prob.clone()
    for row, old, new in shared:
        prob[row, :, new] += prob[row, :, old]
        prob[row, :, old] = 0
    return prob


@torch.inference_mode()
def write(base, extra, ink, batch, *, limit=a.LIMIT, replace=None):
    if not batch or not 1 <= limit <= a.LIMIT:
        raise ValueError("Expected a batch and a reply limit from 1 to 128")
    counts = [len(m.objects) for m in batch]
    size = len(batch)
    net = (
        Active(base, extra, torch.tensor(counts, device=base.output.device))
        if any(counts)
        else base
    )
    offsets = base.shape.rows
    page, state = prefills(net, [x.run for x in batch])
    shared = list(aliases(ink, batch))
    cells, reading, marks, lengths, asked = ([[] for _ in batch] for _ in range(5))
    stop = [False] * size
    for step in range(limit):
        _, p = state.masses()
        wins = 1 + merge(p, shared).argmax(-1)
        seen = []
        for i, (k,) in enumerate(wins.tolist()):
            if stop[i] or k == a.STOP:
                stop[i] = True
                seen.append([a.STOP])
                continue
            msg = batch[i]
            data = msg.emit(ink, k)
            if replace:
                data = replace(i, step, data)
            raw, named = data
            actual = msg.recover(ink, raw, named)
            if replace is None and actual != k:
                raise ValueError("Emitted pixels changed the decision")
            if len(cells[i]) + len(raw) > 4096:
                raise ValueError("The reply exceeds the visual packet size")
            cells[i].extend(raw)
            reading[i].extend(named)
            asked[i].append(k)
            marks[i].append(actual)
            lengths[i].append(len(raw))
            seen.append([feedback(offsets, actual)])
        if all(stop) or step + 1 == limit:
            break
        page, state = append(net, page, wins.new_tensor(seen))
    replies = []
    for i, msg in enumerate(batch):
        packet = None
        if cells[i]:
            packet = PairedStrip(Folio(tuple(cells[i])), Folio(tuple(reading[i]))).eqr
        reply = Answer(
            packet,
            "eos" if stop[i] else "limit",
            tuple(marks[i]),
            tuple(lengths[i]),
            tuple(asked[i]),
        )
        if not reply.matches(msg, ink):
            raise ValueError("Cannot replay visible decisions")
        replies.append(reply)
    return replies
