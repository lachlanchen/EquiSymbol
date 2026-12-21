"""Continue or reread a visual source with one causal key/value allocation.

A page is prefilled before any question. After a complete response the page
handle is a view of the same cache as the conversation. Keeping a reference
to a returned Exchange never keeps that cache alive.
"""

from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager

import torch
from radial.stream_folio import Glyph

from . import (
    foveal,
    mixed,
    open_sheet,
    reading,
    reading_field as field,
    session,
    sightline,
    sightline_session as speech,
)


def pairs(cache, length):
    result = []
    for layer in cache.layers:
        item = (layer.keys, layer.values)
        for t in item:
            if (
                t.ndim != 4
                or t.shape[0] != 1
                or t.shape[-2] != length
                or t.stride(-1) != 1
            ):
                raise ArithmeticError("Unexpected cache geometry")
        result.append(item)
    if not result:
        raise ArithmeticError("Missing attention states")
    return result


@dataclass(frozen=True)
class Layer:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True)
class Columns:
    """Only the read interface of Past. attach creates an independent mutable cache."""

    layers: tuple[Layer, ...]

    def get_seq_length(self):
        return self.layers[0].keys.shape[-2]


def wrapper(past, layers):
    # Importing a view into DynamicCache would concatenate it with an empty
    # buffer and inadvertently keep a second full copy of the page.
    return session.Past(past.content, Columns(tuple(Layer(k, v) for k, v in layers)))


def same_bits(left, right):
    """Check every key and value, including the sign of a zero."""
    checks = []
    for a, b in zip(pairs(left.keys, left.n), pairs(right.keys, right.n), strict=True):
        for x, y in zip(a, b, strict=True):
            if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
                return False
            checks.append(torch.eq(x.view(torch.uint8), y.view(torch.uint8)).all())
    return torch.stack(checks).all().item()


def rebase(page, branch):
    """Cut a view on the *new* live branch and verify it before commit."""
    if (
        not page.n < branch.n
        or page.content.ids != branch.content.ids[: page.n]
        or branch.content.planes[0] is not page.content.planes[0]
    ):
        raise ArithmeticError("Different page at the start of the conversation")
    part = wrapper(
        page,
        (
            tuple(t.narrow(-2, 0, page.n) for t in pair)
            for pair in pairs(branch.keys, branch.n)
        ),
    )
    if not same_bits(part, page):
        raise ArithmeticError("The page changed during the request")
    return part


def clone(page):
    """Drop the complete backing allocation with all earlier answers."""
    return wrapper(
        page,
        (
            tuple(t.clone(memory_format=torch.contiguous_format) for t in pair)
            for pair in pairs(page.keys, page.n)
        ),
    )


def tensors(past):
    if past is not None:
        for pair in pairs(past.keys, past.n):
            yield from pair


def memory(root, history):
    """Actual untyped storage, deduplicated by device and base pointer."""

    def blocks(items):
        result = {}
        for t in items:
            storage = t.untyped_storage()
            key = (t.device, storage.data_ptr())
            result[key] = storage.nbytes()
        return result

    a, b = blocks(tensors(root)), blocks(tensors(history))
    both = bool(a and b)
    if both and a != b:
        raise ArithmeticError("The page still has a separate allocation")
    prefix = sum(t.numel() * t.element_size() for t in tensors(root))
    return dict(
        page=0 if root is None else root.n,
        branch=0 if history is None else history.n,
        viewed=both,
        bytes=sum((a | b).values()),
        prefix_bytes=prefix,
        additional_bytes_if_separate=prefix if both else 0,
    )


@dataclass(frozen=True)
class State:
    source: reading.Input | None = None
    mode: str | None = None
    root: session.Past | None = None
    history: session.Past | None = None

    def report(self):
        return memory(self.root, self.history)


def build(reader, page, mode):
    item = open_sheet.Sheet(reader, page, mode)
    try:
        return item._past
    finally:
        item.close()


def request(reader, q, root, *, document, sight):
    page = root.content.planes[0]
    if (
        not document
        and not sight
        and q.page is None
        and q.lexical(reader.proc.tokenizer) is None
    ):
        runs = mixed.runs(q)
        if any(isinstance(x, str) and x.strip() for x in runs) and any(
            isinstance(x, Glyph) for x in runs
        ):
            return mixed.arrange(reader.proc, runs, page=page)
    target, line = open_sheet.request(
        reader.proc, page, q, document=document, sight=sight
    )
    return mixed.Plan(
        target, "document" if document else "readback" if line is not None else "vision"
    )


class Notebook:
    """An independent turn supplies its own page. A follow-up supplies none.

    Reuse a positioned Input when sending more questions about the same source.
    Only a stopped response with room for the next turn can be continued.
    Keep the reader frozen for the lifetime of this object.
    """

    def __init__(self, reader):
        if reader.net.training:
            raise ValueError("Use a frozen model")
        self.reader = reader
        with reader.lock:
            self._stamp = open_sheet._identity(reader)
        self._state = State()
        self._active = False

    @property
    def history(self):
        return self._state.history

    @property
    def page(self):
        return self._state.source

    def storage(self):
        with self.reader.lock:
            return self._state.report()

    def close(self):
        with self.reader.lock:
            if self._active:
                raise RuntimeError("An answer is in progress")
            self._state = State()

    @torch.inference_mode()
    def forget(self):
        """Clear the conversation but retain the original page."""
        with self.reader.lock:
            if self._active:
                raise RuntimeError("An answer is in progress")
            s = self._state
            if s.history is not None:
                self._state = State(s.source, s.mode, clone(s.root) if s.root else None)

    @contextmanager
    def tentative(self):
        """Restore the previously live state on a failed export."""
        with self.reader.lock:
            old = self._state
            try:
                yield
            except BaseException:
                self._state = old
                raise

    def ask(
        self,
        *question,
        page=None,
        mode="full2560",
        follow=False,
        sight=False,
        document=False,
        limit=None,
        before_feedback=None,
    ):
        with self.reader.lock:
            if self._active:
                raise RuntimeError("Nested answer")
            self._active = True
            try:
                return self._answer(
                    question,
                    page,
                    mode,
                    follow,
                    sight,
                    document,
                    limit,
                    before_feedback,
                )
            finally:
                self._active = False

    @torch.inference_mode()
    def _answer(self, parts, page, mode, follow, sight, document, limit, callback):
        r, s = self.reader, self._state
        if self._stamp != open_sheet._identity(r):
            raise RuntimeError("Reader changed while the notebook was open")
        if any(not isinstance(v, bool) for v in (follow, sight, document)):
            raise ValueError("Expected boolean reading options")
        if mode not in foveal.UNIFORM:
            raise ValueError("Use a uniform page view")
        if follow and (page is not None or document or s.history is None):
            raise ValueError("A follow-up needs a complete turn and no new source")
        if limit is None:
            limit = field.CAP if document else 192
        if document and (sight or page is None or limit != field.CAP):
            raise ValueError(
                "Short answers take an exactly readable question and a source"
            )
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Choose 1 to 512 decisions")
        q = r.compose(*parts)
        rebuilt = False
        if not follow and page is not None:
            src = r.inspect(page)
            view = mode
            if s.source == src and s.mode == mode and s.root is not None:
                root = s.root
            else:
                root = build(r, src, mode)
                rebuilt = True
            previous = root
            plan = request(r, q, root, document=document, sight=sight)
            target = plan.target
        else:
            src, view, root, previous = (
                (s.source, s.mode, s.root, s.history)
                if follow
                else (None, None, None, None)
            )
            plan = speech.compile_request(r, q, None, mode, sight=sight)
            target = (
                speech.extend(r.proc.tokenizer, previous, plan.target)
                if follow
                else plan.target
            )
        answer, branch = speech.compose(r.net, target, previous, limit, callback)
        if root is not None:
            if branch is not None:
                root = rebase(root, branch)
            elif not rebuilt and s.history is not None:
                root = clone(root)
        direct = plan.route in ("readback", "document")
        observed = (
            q.lexical(r.proc.tokenizer)
            if direct
            else session.View(q.picture(), plan.target.planes[-1], q.page, q.glyphs)
        )
        reused = previous.n if previous is not None and not rebuilt else 0
        result = session.Result(
            answer, observed, "reading-desk", len(target.ids), reused, follow, False
        )
        next_state = State(src, view, root, branch)
        memory = next_state.report()
        about = dict(r.about, notebook=memory, opened_page=rebuilt)
        reply = sightline.Reply(
            about,
            reading.Turn(q, src, direct, result),
            view or (mode if target.planes else "alphabet"),
            limit,
            tuple(map(field.shape, target.planes)),
        )
        entry = speech.Exchange(reply, plan.receipt())
        if self._stamp != open_sheet._identity(r):
            raise RuntimeError("Reader changed during the request")
        self._state = next_state
        return entry
