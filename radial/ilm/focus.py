"""Bring an entire visual tape into reach of a finite page writer.

The alignment pass sees every candidate position. The generative pass sees
only the disclosed ranges. A lift always points into the original tape.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from ..stream_scroll import CAPACITY, WIDTH, Address
from ..stream_folio import Folio
from .language import Lens
from .workbench import ILM

SLOTS = 4096
CUE = CAPACITY - 4 * WIDTH  # largest complete question supported by the scrolling reader


def _picture(tape, spans):
    return Folio(tuple(g for a, b in spans for g in tape.cells[a:b]))


def _edges(n):
    if n <= CUE:
        return [(0, n)]
    return [(0, CUE // 2), (n - CUE // 2, n)]


def _window(reader, cue, tape, start, stop, room):
    """Centre one interval on the protected selection. Use the full budget at edges."""
    if not WIDTH <= room < stop - start:
        raise ValueError("Window cannot contain a complete reader selection")
    region = tape.cells[start:stop]
    answer = reader.select(cue, region, mode="aligned")
    point, errors = Address.receive(answer.packet)
    if (
        any(errors)
        or point.left != answer.left
        or point.cells(region) != answer.visual
        or not isfinite(answer.score)
    ):
        raise ValueError("Inconsistent reader selection")
    a, b = start + int(point.left), start + int(point.right)
    left = min(stop - room, max(start, (a + b - room) // 2))
    assert start <= left <= a < b <= left + room <= stop
    return (left, left + room), dict(
        search=[start, stop],
        selected=[a, b],
        score=float(answer.score),
        anchor=answer.visual.fingerprint,
        cue=cue.fingerprint,
    )


def plan(reader, q, p=None):
    """Return ranges in original coordinates. All intervals exclude their right endpoint."""
    # START, USER, END, optional SOURCE and END, ASSISTANT
    cap = SLOTS - (4 if p is None else 6)
    nq, np = len(q), len(p) if p is not None else 0
    facts = {}
    question = [(0, nq)]
    cue = _edges(nq)
    if nq > cap - min(WIDTH, np):
        # Very long first turn. Keep its two edges and select within its interior.
        # Split the available room equally where both fields are long.
        available = max(cap // 2, cap - np)
        a, b = cue[0][1], cue[1][0]
        middle, facts["question"] = _window(reader, _picture(q, cue), q, a, b, available - CUE)
        question = [cue[0], middle, cue[1]]
    fields = {"question": question}
    if p is not None:
        room = cap - sum(b - a for a, b in question)
        if np > room:
            focus, facts["source"] = _window(reader, _picture(q, cue), p, 0, np, room)
            fields["source"] = [focus]
        else:
            fields["source"] = [(0, np)]
    return fields, facts, cue


class PageWriter(ILM):
    """Apply the existing visual selector only if the writer would overflow."""

    def write(self, question, source=None, **options):
        q = self.stream(question)
        p = None if source is None else self.stream(source)
        if len(q) + (4 if p is None else 6 + len(p)) <= SLOTS:
            return super().write(q, p, **options)
        inputs = dict(question=q)
        if p is not None:
            inputs["source"] = p
        spans, details, cue = plan(self.reader, q, p)
        mapping = {k: tuple(i for a, b in v for i in range(a, b)) for k, v in spans.items()}
        images = {k: _picture(inputs[k], v) for k, v in spans.items()}
        ans = self.pen.write(images["question"], images.get("source"), **options)
        labels = list(ans.projection.cells)
        origins = []
        for j, r in enumerate(ans.origin):
            if r["action"] == "lift":
                k, i = r["field"], r["position"]
                if (
                    k not in mapping
                    or isinstance(i, bool)
                    or not isinstance(i, int)
                    or not 0 <= i < len(mapping[k])
                    or images[k].cells[i] != ans.visual.cells[j]
                ):
                    raise ValueError("A copied glyph has a different source")
                original = mapping[k][i]
                labels[j] = inputs[k].doc.readings[original] if options.get("project", True) else None
                r = dict(r, position=original)
            origins.append(r)
        focus = dict(
            policy="aligned",
            cue=[list(x) for x in cue],
            search=details,
            ranges={k: [list(x) for x in v] for k, v in spans.items()},
            original={k: dict(size=len(v), visual=v.fingerprint) for k, v in inputs.items()},
            visible={k: dict(size=len(v), visual=v.fingerprint) for k, v in images.items()},
            event_coordinates="local",
            origin_coordinates="original",
        )
        return replace(
            ans,
            origin=tuple(origins),
            projection=Lens(tuple(labels)),
            trace=dict(ans.trace or {}, focus=focus),
        )
