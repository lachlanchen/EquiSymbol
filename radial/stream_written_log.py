"""Replay a picture reply exactly, using only the original page and a compact record.

The payload stores byte strokes in a greyscale PNG. A lifted run refers to
cells on the authenticated input page. This representation is useful when
many independent questions share a book. Use stream_ink_sheet.sheet instead
for a portable answer which needs no source.
"""

from __future__ import annotations

import base64
from hashlib import sha256
import math
import numpy as np
import torch

from .stream_written_page import Page, Answer, read_bytes, Fragment, visual
from .stream_visible_steps import Event, Emission
from .stream_visible_reply import DRAW, LIFT, HALT, IGNORE
from .stream_picture_check import pack

VERSION = "picture-answer/1"


def original(page: Page) -> str:
    if not isinstance(page, Page):
        raise TypeError("A source page is required")
    h = sha256(b"visible-input/1")
    h.update(bytes(page.roles))
    h.update(bytes.fromhex(page.cells.fingerprint))
    return h.hexdigest()


def write(page: Page, answer: Answer) -> dict:
    """Commit the rendered reply. No character interpretation is involved."""
    if Answer.render(page, answer.decisions) != answer:
        raise ValueError("Visible cells differ from decisions")
    drawings = b"".join(e.ink for e in answer.decisions.events if e.verb == DRAW)
    strokes = None
    if drawings:
        v = torch.from_numpy(np.frombuffer(drawings, dtype=np.uint8).copy()).reshape(1, -1, 256)
        strokes = base64.b64encode(pack(v)).decode("ascii")
    return dict(
        format=VERSION,
        page=original(page),
        answer=answer.cells.fingerprint,
        stop=answer.stop,
        trace=answer.trace(),
        png=strokes,
    )


def event(raw, stamps, offset):
    if not isinstance(raw, dict) or set(raw) - {
        "verb",
        "logp",
        "inspected",
        "ties",
        "begin",
        "end",
        "address",
        "next_bound",
        "offset",
        "width",
    }:
        raise ValueError("Unrecognized event fields")

    def integer(name, lo, hi):
        n = raw[name]
        if isinstance(n, bool) or not isinstance(n, int) or n < lo or n > hi:
            raise ValueError("Invalid visual event index")
        return n

    def scalar(name):
        x = raw[name]
        if not isinstance(x, float) or not math.isfinite(x) or x > 0:
            raise ValueError("Invalid log probability")
        return x

    try:
        verb = integer("verb", 0, IGNORE - 1)
        if integer("offset", 0, 4096) != offset:
            raise ValueError("Nonsequential reply")
        pointer = verb == LIFT
        x = Event(
            verb,
            scalar("logp"),
            next(stamps) if verb == DRAW else None,
            integer("begin", 0, 4095) if pointer else None,
            integer("end", 0, 4095) if pointer else None,
            scalar("address") if pointer else None,
            integer("inspected", 0, 4096),
            scalar("next_bound") if "next_bound" in raw else None,
            integer("ties", 0, 4096**2),
        )
        if x.size != integer("width", 0, 4096) or x.size + offset > 4096:
            raise ValueError("Wrong emitted cell count")
        return x
    except (KeyError, StopIteration) as exc:
        raise ValueError("Missing event data") from exc


def read(page: Page, record: dict) -> Answer:
    """Recreate all RGBA cells. Reject partial, foreign and inconsistent records."""
    if (
        not isinstance(record, dict)
        or set(record) != {"format", "page", "answer", "stop", "trace", "png"}
        or record["format"] != VERSION
        or record["page"] != original(page)
        or not isinstance(record["trace"], list)
        or len(record["trace"]) > 2048
        or not isinstance(record["stop"], str)
    ):
        raise ValueError("Wrong input page or record")
    data = record["png"]
    if data is not None:
        if not isinstance(data, str) or len(data) > 2**20:
            raise ValueError("Invalid drawing payload")
        raw = base64.b64decode(data, validate=True)
        stamps = iter(x.tobytes() for x in visual.read_sheet(raw).numpy())
    else:
        stamps = iter(())
    sequence = []
    offset = 0
    for row in record["trace"]:
        x = event(row, stamps, offset)
        sequence.append(x)
        offset += x.size
    if next(stamps, None) is not None or (data is None) != (not any(x.verb == DRAW for x in sequence)):
        raise ValueError("Unconsumed stamps")
    answer = Answer.render(page, Emission(tuple(sequence), record["stop"]))
    if answer.cells.fingerprint != record["answer"] or answer.trace() != record["trace"]:
        raise ValueError("Changed trace or visible answer")
    # Independently compare the full returned cells, without reducing marks to glyph names.
    count = 0
    for x in sequence:
        if x.verb == HALT:
            continue
        block = answer.parts[count]
        count += 1
        if x.verb == DRAW and (
            not isinstance(block, Fragment) or read_bytes(block.cells.cells[0]) != x.ink
        ):
            raise ValueError("Drawing changed on paper")
        if x.verb == LIFT and (
            not isinstance(block, Fragment) or block.cells.cells != page.positions[x.begin : x.end + 1]
        ):
            raise ValueError("Source crop changed")
    return answer
