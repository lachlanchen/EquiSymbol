"""Make the next decoder input by reading the just-written image.

The language state never sees the display string. The retained image is the
one the observer used. A caller can replace a glyph before the next step.
"""

from dataclasses import dataclass
from hashlib import sha256

import torch

from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio
from . import addresses as a


@dataclass(frozen=True)
class Reply:
    actions: tuple[int, ...]
    stop: str
    packet: bytes | None
    text: str
    edited: int = 0

    @property
    def finished(self):
        return self.stop == "eos" and self.packet is not None

    def record(self):
        return dict(
            actions=list(self.actions),
            stop=self.stop,
            text=self.text,
            edited=self.edited,
            packet=None if not self.packet else sha256(self.packet).hexdigest(),
        )


class Sheet:
    """One stream per reader. Invoke a possible intervention on the physical mark."""

    def __init__(self, ink, size, replace=None):
        self.ink, self.size, self.replace = ink, size, replace
        self.rows = [[] for _ in range(size)]
        self.stopped = [False] * size
        self.edits = [0] * size
        self.attempts = [[] for _ in range(size)]

    def __call__(self, winner):
        if tuple(winner.shape) != (self.size, 1):
            raise ValueError("One visual action per writing hand is required")
        result = []
        for i, (action,) in enumerate(winner.detach().cpu().tolist()):
            if self.stopped[i]:
                if action != a.STOP:
                    raise ValueError("More ink after the stop action")
                result.append([a.STOP])
                continue
            self.attempts[i].append(action)
            if action == a.STOP:
                self.stopped[i] = True
                result.append([a.STOP])
                continue
            cell = self.ink.mark(action)
            if self.replace is not None:
                cell = self.replace(i, len(self.rows[i]), cell)
            try:
                readback = self.ink.address(cell)
            except KeyError as exc:
                raise ValueError(
                    "An inserted mark is outside this writer's alphabet"
                ) from exc
            self.edits[i] += int(readback != action)
            self.rows[i].append(cell)
            result.append([readback])
        return winner.new_tensor(result)

    def replies(self, committed, limit):
        stream = committed.detach().cpu().tolist()
        if len(stream) != self.size:
            raise ValueError("Wrong number of recovered replies")
        for i, sequence in enumerate(stream):
            n = len(self.rows[i])
            if (
                self.stopped[i]
                and sequence[n:] == [a.STOP] * (len(sequence) - n)
                and n < len(sequence)
            ):
                reason = "eos"
            elif not self.stopped[i] and len(sequence) == limit == n:
                reason = "limit"
            else:
                raise ValueError("Inconsistent image and generation boundaries")
            chosen = sequence[:n]
            if not self.edits[i] and self.attempts[i] != chosen + (
                [a.STOP] if self.stopped[i] else []
            ):
                raise ValueError("Model chose a different mark from the retained image")
            packet = None
            text = ""
            if n:
                marks = Folio(tuple(self.rows[i]))
                packet = PairedStrip(marks, marks).eqr
                if self.ink.reopen(packet) != chosen:
                    raise ValueError("Packet no longer matches actual decoder history")
                # This is the first use of any language label.
                text = self.ink.display(packet)
            yield Reply(tuple(chosen), reason, packet, text, self.edits[i])


@torch.no_grad()
def write(writer, ink, source, *, replace=None, limit=a.LIMIT):
    if writer.legacy:
        raise ValueError("The vocabulary control is not a glyph writer")
    observer = Sheet(ink, len(source), replace)
    committed = writer.free(source, observer, limit=limit)
    return list(observer.replies(committed, limit))
