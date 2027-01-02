"""Write from ink and return the source packet of any verbatim answer."""

from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch

from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_ink import write
from equisymbol.phrase_ink.alphabet import MAX_MARKS
from .law import Page
from .tape import BARRIER


@dataclass
class Frames:
    tape: object
    example: object
    source: bytes
    page: Page

    @classmethod
    def see(cls, tape, source, question):
        x = tape.inspect(source, question)
        if not x.within:
            raise ValueError("Too many visual groups for a complete page and question")
        page = Page(tape.abc.paths, tape.abc.indices, x.page, barrier=BARRIER)
        return cls(tape, x, source, page)

    def locate(self, recipe):
        spot = self.page.cursor()
        for k in recipe:
            try:
                spot.advance(k)
            except ValueError:
                return []
        return spot.intervals()

    def copy(self, answer, hits):
        if not hits:
            return None
        anchor = PairedStrip.loads(self.source).select(*hits[0])
        if anchor.reading.fingerprint != PairedStrip.loads(answer).reading.fingerprint:
            raise ValueError("The generated reading differs at the indicated location")
        return anchor.eqr


def digest(packet):
    return sha256(packet).hexdigest() if packet else None


class Writer:
    def __init__(self, tape, net):
        self.tape = tape
        self.net = net
        self.widths = np.asarray([len(v) for v in tape.abc.paths], dtype=np.int16)
        self.maximum = int(self.widths.max())

    def select(self, row, room, cursor=None):
        if room <= 0:
            raise ValueError("Already at limit")
        logits = np.asarray(row, dtype=np.float64)
        if (
            logits.ndim != 1
            or len(logits) != len(self.widths)
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Malformed model answer")
        if room < self.maximum:
            logits = logits.copy()
            logits[self.widths > room] = -np.inf
        free = int(logits.argmax())
        norm = logits[free]
        total = float(np.exp(logits - norm).sum())
        legal = int(
            len(logits) if room >= self.maximum else (self.widths <= room).sum()
        )
        if cursor is None:
            which = free
            retained = 1.0
            probability = 1.0 / total
        else:
            keys = cursor.options()
            if room < self.maximum:
                keys = keys[self.widths[keys] <= room]
            scores = logits[keys]
            which = int(keys[scores.argmax()])
            denominator = float(np.exp(scores - logits[which]).sum())
            probability = 1.0 / denominator
            retained = float(np.exp(logits[which] - norm) * denominator / total)
            legal = len(keys)
        return dict(
            action=which,
            free=free,
            probability=probability,
            free_probability=1.0 / total,
            legal=legal,
            retained=retained,
        )

    @torch.inference_mode()
    def batch(self, frames, mode, observe=None):
        if not frames or mode not in ("page", "free"):
            raise ValueError("Use page or free with at least one question")
        tape = self.tape
        if any(x.tape is not tape for x in frames):
            raise ValueError("Different glyph inventory")
        histories = [[] for _ in frames]
        glyphs = [[] for _ in frames]
        stats = [[] for _ in frames]
        visits = [f.page.cursor() if mode == "page" else None for f in frames]
        live = set(range(len(frames)))
        logits, state = write.begin(self.net, [v.example.line for v in frames])
        while live:
            follow = [0] * len(frames)
            choices = logits.float().cpu().numpy()
            for i in sorted(live):
                cur = visits[i]
                seen = len(glyphs[i])
                room = MAX_MARKS - seen
                decision = self.select(choices[i], room, cur)
                if observe is not None:
                    observe(i, len(histories[i]), room, choices[i], cur, decision)
                k = decision["action"]
                if cur is not None:
                    cur.advance(k)
                if k:
                    reread, marks = tape.abc.feedback(tape.ink, k)
                    if reread != k:
                        raise ValueError("Unreadable writer output")
                    glyphs[i].extend(marks)
                    follow[i] = reread
                if not k or len(glyphs[i]) == MAX_MARKS:
                    live.remove(i)
                p = decision["probability"]
                histories[i].append(
                    (k, decision["free"], p, decision["free_probability"], k)
                )
                stats[i].append(
                    dict(
                        **decision,
                        start=seen,
                        end=len(glyphs[i]),
                        matches=len(cur.intervals()) if cur else None,
                    )
                )
            if live:
                logits, state = write.after(self.net, state, follow)
        answers = []
        for f, m, h, rows, cur in zip(
            frames, glyphs, histories, stats, visits, strict=True
        ):
            result = write.output(tape.ink, tape.abc, m, h, mode)
            packet = result["packet"]
            spans = f.locate(k[0] for k in h)
            if cur and (spans != cur.intervals() or bool(packet) != bool(spans)):
                raise ValueError("The quotation left the page")
            cut = f.copy(packet, spans)
            stop = result["stop"]
            status = "limit" if stop == "limit" else "answer" if packet else "declined"
            answers.append(
                dict(
                    mode=mode,
                    packet=packet,
                    quote=cut,
                    text=result["text"],
                    stop=stop,
                    status=status,
                    decisions=rows,
                    glyphs=len(m),
                    matches=len(spans),
                    interval=list(spans[0]) if spans else None,
                )
            )
        return answers

    def read(self, page, question, mode="page"):
        return self.batch([Frames.see(self.tape, page, question)], mode)[0]
