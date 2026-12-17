"""Common request boundary. Timing starts before the page is decoded."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from hashlib import sha256
import json

import numpy as np
import torch

from equisymbol.page_inquiries import Engine, Inquiry
from equisymbol.phrase_system import LIMIT
from research.evidence_geometry import program as p
from research.visual_uncertainty import emit as run
from research.stream_legend import sha

ARM = ("serial", "open", "retained")
PUBLIC = Path("evidence/stream-v1/page-inquiries")
PRIVATE = Path(".local/stream-v1/page-inquiries")
RULE = "7f94a24f09f8300a112ebaf4bf0e41a8d8a3bf9b42284b5f62f207db3ec2b11b"
CODE = (
    *p.CODE,
    "equisymbol/page_inquiries.py",
    "equisymbol/field_system.py",
    "equisymbol/reading_session.py",
    "equisymbol/phrases.py",
    "equisymbol/phrase_system.py",
    "equisymbol/phrase_execution.py",
    "equisymbol/phrase_reader.py",
    "equisymbol/open_page.py",
    "equisymbol/alphabet_tiles.py",
    "equisymbol/visual_moments.py",
    "equisymbol/visual_cache.py",
    "research/page_inquiries/runtime.py",
    "research/page_inquiries/test_memory.py",
)
CAMERA = {
    "No detected centers",
    "Excessive crop count or area",
    "No valid sequence of lines",
    "Invalid or excessive line detections",
    "No visible line",
    "Image band exceeds limit",
    "Page too wide",
}


def code(*files):
    assert __debug__ and sha(PUBLIC / "protocol.md") == RULE
    return dict(rule=RULE, files={str(k): sha(k) for k in (*CODE, *files)})


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(row):
    return digest(json.dumps(row, allow_nan=False, sort_keys=True).encode())


def cut(page):
    if page is None:
        return None
    return page.native.field.base


def units(tensors):
    return sum(
        {
            int(t.untyped_storage().data_ptr()): int(t.untyped_storage().nbytes()) for t in tensors
        }.values()
    )


def footprint(page):
    if page is None:
        return {}
    if isinstance(page, Inquiry):
        return page.storage()
    field = cut(page)
    raw = field.original
    ink = field.plane.nbytes if hasattr(field, "plane") else raw.width * raw.height * len(raw.getbands())
    memory = page.native.optical
    tensors = [] if memory is None else list(vars(memory).values())
    assert all(isinstance(t, torch.Tensor) for t in tensors)
    return dict(
        positions=len(field),
        device_bytes=units(tensors),
        original_bytes=ink,
        coordinates=field.boxes.nbytes,
        observations=field.confidence.nbytes + field.choices.nbytes,
    )


@dataclass
class Output:
    source: object
    answer: object
    reply: dict

    # Later verification and serialization never enter the measured response.
    def record(self):
        row = dict(self.reply)
        if self.answer is not None:
            row.update(visible=self.answer.visual.fingerprint, observed=self.answer.evidence.fingerprint)
            for name in ("visual", "evidence"):
                row[name] = digest(run.original.serialize(getattr(self.answer, name)))
        return row


@torch.inference_mode()
def request(which, base, actor, raw, questions):
    """The second request cannot influence the first or its measured latency."""
    dev = base.device
    outputs = []
    page = reason = None
    torch.cuda.synchronize(dev)
    t = perf_counter_ns()
    ticks = []
    if which != "serial":
        try:
            page = actor.open(raw)
        except ValueError as exc:
            if str(exc) not in CAMERA:
                raise
            reason = str(exc)
    if which not in ARM:
        raise ValueError("Unknown actor")
    for question in questions:
        q = base.model.prepare(question)
        source = answer = None
        error = message = None
        if which == "serial":
            try:
                data = actor.observe(q, raw, controls=False)
                source = data.field
                if data.head is not None:
                    answer = data.answer(actor.attention)
            except ValueError as exc:
                if str(exc) not in CAMERA:
                    raise
                reason = str(exc)
        elif page is not None:
            source = cut(page)
            if len(q) + len(page) <= LIMIT:
                if isinstance(page, Inquiry):
                    answer = page.answer(q)
                else:
                    answer = page.observe(q).answer(base.attention)
        if source is None:
            error, message = "camera", reason
        elif answer is None:
            error, message = "width", "recovered length exceeds the registered window"
        torch.cuda.synchronize(dev)
        letters = None if answer is None else answer.spelling()
        torch.cuda.synchronize(dev)
        ticks.append(perf_counter_ns())
        # Retain objects for tests outside the measured session.
        outputs.append((q, source, answer, error, message, letters))
        if which == "serial":
            reason = None
    assert len(ticks) == 2 and len(outputs) == 2
    result = []
    for q, source, answer, error, message, letters in outputs:
        reply = dict(length=len(q), question=q.working.fingerprint, error=error, reason=message)
        if letters is not None:
            reply.update(
                left=answer.left,
                right=answer.right,
                score=answer.probability,
                spelling=letters.text,
                holes=list(letters.holes),
            )
        result.append(Output(source, answer, reply))
    return (
        result,
        dict(first=ticks[0] - t, second=ticks[1] - ticks[0], total=ticks[1] - t),
        footprint(page),
    )


def actor(base, mode, execution):
    if mode == "serial":
        from research.evidence_geometry.execution import deploy

        return base if execution == "ordinary" else deploy(base, execution)
    if mode == "open":
        return base
    if mode == "retained":
        return Engine(base)
    raise ValueError(mode)


def summary(observations):
    if not observations:
        return {}
    a = np.asarray(observations)
    return dict(
        items=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        maximum=int(a.max()),
    )
