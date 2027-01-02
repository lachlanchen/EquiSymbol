"""Batched visual quotations with an independent sheet of unknown glyphs per request."""

import torch
from equisymbol.answer_runs.decoder import Writer as BaseWriter, Frames
from equisymbol.phrase_ink import write
from equisymbol.phrase_ink.alphabet import MAX_MARKS
from .model import Attached


class Pen:
    def __init__(self, book, base, table):
        self.book = book
        if book.offset != base.shape.choices:
            raise ValueError("Incorrect permanent alphabet")
        self.net = Attached(base, table)
        self.selectors = {}

    def see(self, page, question):
        local = self.book.open(page, question)
        return Frames.see(local, page, question)

    def selector(self, n):
        if n not in self.selectors:
            # Scores beyond the active set are never in either normalizer.
            entry = BaseWriter(self.book, self.net)
            entry.widths = entry.widths[: self.book.offset + n]
            self.selectors[n] = entry
        return self.selectors[n]

    @torch.inference_mode()
    def batch(self, frames):
        if not frames or any(v.tape.book is not self.book for v in frames):
            raise ValueError("One base table per batch")
        logits, state = write.begin(self.net, [v.example.line for v in frames])
        live = set(range(len(frames)))
        trails = [[] for _ in frames]
        letters = [[] for _ in frames]
        visits = [v.page.cursor() for v in frames]
        while live:
            follow = [0] * len(frames)
            values = logits.float().cpu().numpy()
            for i in sorted(live):
                tape = frames[i].tape
                writer = self.selector(len(tape.physical))
                cur = visits[i]
                pos = len(letters[i])
                step = writer.select(
                    values[i, : len(writer.widths)], MAX_MARKS - pos, cur
                )
                k = step["action"]
                cur.advance(k)
                if k:
                    j, cells = tape.abc.feedback(tape.ink, k)
                    if j != k:
                        raise ValueError("The next state cannot reread its own output")
                    follow[i] = j
                    letters[i].extend(cells)
                if not k or len(letters[i]) == MAX_MARKS:
                    live.remove(i)
                trails[i].append(
                    dict(
                        **step,
                        start=pos,
                        end=len(letters[i]),
                        matches=len(cur.live) if cur.width else 0,
                    )
                )
            if live:
                logits, state = write.after(self.net, state, follow)
        return [
            finish(v, g, w, c)
            for v, g, w, c in zip(frames, letters, trails, visits, strict=True)
        ]

    def read(self, page, question):
        return self.batch([self.see(page, question)])[0]


def finish(frame, cells, steps, visit):
    tape = frame.tape
    plan = [
        (w["action"], w["free"], w["probability"], w["free_probability"], w["action"])
        for w in steps
    ]
    out = write.output(tape.ink, tape.abc, cells, plan, "page")
    locations = frame.locate(w[0] for w in plan)
    packet = out["packet"]
    if locations != visit.intervals() or bool(packet) != bool(locations):
        raise ValueError("Citation left the page")
    cut = frame.copy(packet, locations)
    stop = out["stop"]
    status = "limit" if stop == "limit" else "answer" if packet else "declined"
    return dict(
        mode="page",
        packet=packet,
        quote=cut,
        text=out["text"],
        stop=stop,
        status=status,
        decisions=steps,
        glyphs=len(cells),
        matches=len(locations),
        interval=list(locations[0]) if locations else None,
        register=dict(
            size=len(tape.physical),
            overflow=tape.overflow,
            returned=sum(k >= tape.book.first for k in cells),
        ),
    )
