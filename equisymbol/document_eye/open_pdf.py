"""Search an attached PDF with a single transfer of the page encoder.

Only page vectors, the PDF digest and the raster identities survive between
independent requests. There is no text layer and no cache of questions.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, get_ident
from time import monotonic, perf_counter

import numpy as np

from . import embedding, library, pages, routes


def numbered(data, number):
    """An explicit user address requires only the chosen raster."""
    if not isinstance(number, int) or isinstance(number, bool) or number < 1:
        raise ValueError("Use a positive page number")
    raw = library.source(data)
    if not isinstance(raw, bytes):
        raise ValueError("This operation requires a PDF")
    with library.pdf(raw) as doc:
        count = len(doc)
        if number > count:
            raise ValueError("Page out of range")
        im = library.render(doc, number - 1)
    return im, dict(
        book=None,
        number=number,
        count=count,
        pdf=pages.sha(raw),
        rgb=pages.identity(im),
        rank=None,
    )


class _View:
    """The temporary device tensors may be used only by this borrower."""

    def __init__(self, host, active):
        self.host = host
        self.config = host.config
        self.state = active
        self.owner = get_ident()
        self.calls = 0

    def __call__(self, **kwargs):
        import torch

        if self.state is None or self.owner != get_ident():
            raise RuntimeError("Inactive or foreign page reader")
        if (
            self.host.training
            or torch.is_grad_enabled()
            or kwargs.get("use_cache") is not False
        ):
            raise RuntimeError("Inference with independent page states only")
        self.calls += 1
        try:
            return torch.func.functional_call(
                self.host, self.state, (), kwargs, strict=False
            )
        finally:
            # Qwen uses a module attribute to carry an offset across calls to
            # the same decoder. Independent pages have different positions.
            if hasattr(self.host, "rope_deltas"):
                self.host.rope_deltas = None


class _Encoder(embedding.Encoder):
    def __init__(self, owner, active):
        self.processor = owner.processor
        self.device = owner.device
        self.parameters = owner.parameters
        self.model = _View(owner.model.host, active)


@contextmanager
def staging(encoder, *, serial=False):
    """Share the exact CPU checkpoint. Free the borrowed state even on error."""
    import torch

    if serial:
        yield encoder, {}
        return
    model = encoder.model
    gpu = encoder.device.type == "cuda"
    with model._single, torch.inference_mode():
        host = model.host
        state = dict(host.named_parameters())
        state.update(host.named_buffers())
        if (
            host.training
            or not state
            or any(v.device.type != "cpu" or v.requires_grad for v in state.values())
        ):
            raise RuntimeError("Page encoder must use frozen CPU storage")
        if gpu:
            torch.cuda.synchronize(encoder.device)
            torch.cuda.empty_cache()
        start = perf_counter()
        active = {}
        borrowed = None
        details = {}
        try:
            for k, v in state.items():
                active[k] = v.to(encoder.device)
            if gpu:
                torch.cuda.synchronize(encoder.device)
            borrowed = _Encoder(encoder, active)
            details.update(
                stage_s=perf_counter() - start,
                bytes=sum(v.numel() * v.element_size() for v in state.values()),
            )
            yield borrowed, details
        finally:
            if borrowed is not None:
                details["calls"] = borrowed.model.calls
                borrowed.model.state = None
            active.clear()
            if gpu:
                torch.cuda.synchronize(encoder.device)
                torch.cuda.empty_cache()
            if any(
                v.device.type != "cpu" for v in (*host.parameters(), *host.buffers())
            ):
                raise RuntimeError("The page pass retained device storage")


@dataclass(frozen=True)
class _Cached:
    digest: str
    frames: routes.Frames
    until: float


def receipt(frames, query, score, sequence):
    """Allow a complete comparison without retaining a page or query string."""
    return dict(
        identities=list(frames.identities),
        page_vectors=pages.sha(frames.vectors.tobytes()),
        question_vector=pages.sha(query.tobytes()),
        scores=pages.sha(np.asarray(score, dtype="<f8").tobytes()),
        order=[int(i) + 1 for i in sequence],
    )


def search(encoder, picture, data, *, cache=None, serial=False, audit=None):
    """Compute a single ranking. Release accelerator state before writing."""
    start = perf_counter()
    data = library.source(data)
    if not isinstance(data, bytes):
        raise ValueError("Expecting PDF bytes")
    key = pages.sha(data)
    if cache is not None and cache.digest != key:
        raise ValueError("Cached frames belong to a different document")
    with library.pdf(data) as doc:
        count = len(doc)
        with staging(encoder, serial=serial) as (loan, cost):
            if cache is None:
                ids, vectors = [], []
                for n in range(count):
                    pic = library.render(doc, n)
                    ids.append(pages.identity(pic))
                    vec, _ = loan.encode(pic, query=False)
                    vectors.append(vec)
                frames = routes.Frames(tuple(ids), np.stack(vectors))
            else:
                frames = cache.frames
                if len(frames.identities) != count:
                    raise ArithmeticError("Page count changed")
            vector, _ = loan.encode(picture, query=True)
        # Clear all device-side state before the answer model may run again.
        score = frames.scores(vector)
        order, ties, valid = routes.ranking(score)
        if not valid or not np.isfinite(score).all():
            raise ArithmeticError("No page ranked")
        first = int(order[0])
        image = library.render(doc, first)
    rgb = pages.identity(image)
    if rgb != frames.identities[first]:
        raise ArithmeticError("Chosen PDF page changed")
    rank = dict(
        method="picture",
        ties=int(ties),
        results=[dict(page=int(i) + 1, score=float(score[i])) for i in order[:12]],
        reused=cache is not None,
        question=pages.identity(picture),
        seconds=perf_counter() - start,
    )
    if audit is not None:
        audit.update(receipt(frames, vector, score, order), **cost)
    return (
        image,
        dict(book=None, number=first + 1, count=count, pdf=key, rgb=rgb, rank=rank),
        frames,
    )


class OpenPDF:
    """One short-lived visual index per local app. Never save it to disk."""

    def __init__(self, encoder, ttl=120):
        if not isinstance(ttl, int) or not 1 <= ttl <= 120:
            raise ValueError("Use an expiry between 1 and 120 seconds")
        self.encoder = encoder
        self.ttl = ttl
        self.cached = None
        self.lock = RLock()

    def clear(self):
        with self.lock:
            self.cached = None

    def expire(self):
        with self.lock:
            if self.cached is not None and monotonic() >= self.cached.until:
                self.cached = None

    def choose(self, reader, data, question, *, audit=None):
        with self.lock:
            self.expire()
            cache = self.cached
            self.cached = None
            if cache is not None and cache.digest != pages.sha(data):
                cache = None
            image = reader.question(question).picture
            chosen, report, table = search(
                self.encoder, image, data, cache=cache, audit=audit
            )
            self.cached = _Cached(report["pdf"], table, monotonic() + self.ttl)
            return chosen, report
