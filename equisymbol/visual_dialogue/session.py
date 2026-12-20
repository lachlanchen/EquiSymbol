"""Positioned picture input, causal page reuse and editable visual answers.

A session owns one optional page prefix and at most one active conversation.
There is no document index, retrieval tool, automatic task selector or transcript
of the photographs. Two different sessions share only immutable trained weights.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock
from typing import Callable

from PIL import Image
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.visual_trace import _expand
from . import ink, layout, network, prompt
from .surface import Answer, Surface


@dataclass(frozen=True)
class View:
    picture: Image.Image
    plane: prompt.Plane
    positions: layout.Page | None
    supplied: Folio | None

    @property
    def hash(self):
        return ink.visual_hash(self.picture)


def show(proc, detector, value, limit):
    """Every picture prompt passes through the two layers before patching."""
    positions = None
    supplied = None
    if isinstance(value, layout.Page):
        positions = value
        image = value.render()
    elif isinstance(value, bytes):
        image = ink.snapshot(value)
        positions = layout.read(detector, image)
        image = positions.render()
    else:
        if isinstance(value, Carrier):
            value = Carrier.receive(lexicon(), value.payload).ink
        if isinstance(value, Folio):
            supplied = value.strip_labels()
        else:
            supplied = ink.typeset(prompt.drawable(value)).strip_labels()
        image = ink.snapshot(supplied)
    plane = prompt.Plane.prepare(proc, image, limit)
    return View(image, plane, positions, supplied)


def question(proc, source, ask):
    planes = () if source is None else (source.plane,)
    if isinstance(ask, View):
        planes = planes + (ask.plane,)
    elif not isinstance(ask, str):
        raise TypeError("Supply either a visual request or typed words")
    words = prompt.roles(ask, source is not None, isinstance(ask, View))
    ids = prompt.script(proc.tokenizer, words, [p.length for p in planes])
    return prompt.Prompt(ids, planes)


def prefix(proc, source):
    # Keep exactly the prefix through the page's closing vision marker.
    ids = prompt.script(proc.tokenizer, [None], [source.plane.length])
    start = ids.index(prompt.IMAGE_ID)
    after = start + source.plane.length
    if ids[after] != proc.tokenizer.convert_tokens_to_ids("<|vision_end|>"):
        raise ValueError("Incompatible page boundary")
    return prompt.Prompt(ids[: after + 1], (source.plane,))


@dataclass(frozen=True)
class Past:
    content: prompt.Prompt
    keys: object

    @property
    def n(self):
        return len(self.content.ids)

    def attach(self, target):
        # Compare identity for the immutable plane objects. An edit creates a
        # new plane even when the edited text has exactly the same length.
        current = self.content
        if not (
            self.keys.get_seq_length() == self.n < len(target.ids)
            and target.ids[: self.n] == current.ids
            and len(target.planes) >= len(current.planes)
            and all(a is b for a, b in zip(current.planes, target.planes))
        ):
            raise ValueError("Mismatched page or history")
        return _expand(self.keys, 1)


def input_step(trunk, target, past=None):
    begin = 0 if past is None else past.n
    skip = 0 if past is None else len(past.content.planes)
    device = trunk.device
    ids = torch.as_tensor([target.ids], dtype=torch.long)
    mask = torch.ones_like(ids)
    grids = torch.tensor([g.grid for g in target.planes]) if target.planes else None
    pos, _ = prompt.positions(trunk, ids, mask, grids)
    step = dict(
        input_ids=ids[:, begin:].to(device),
        position_ids=pos[:, :, begin:].to(device),
        attention_mask=mask.to(device),
    )
    if len(target.planes) > skip:
        step.update(
            image_grid_thw=grids[skip:].to(device),
            pixel_values=torch.cat([g.values for g in target.planes[skip:]]).to(device),
        )
    return step


def continued(tokenizer, history, turn):
    # The previous model response included its own terminal decision. Retain
    # the generated segmentation rather than retokenizing a printed preview.
    newline = tuple(tokenizer.encode("\n", add_special_tokens=False))
    ids = history.content.ids + (prompt.END,) + newline + turn.ids
    return prompt.Prompt(ids, history.content.planes + turn.planes)


@dataclass(frozen=True)
class Result:
    answer: Answer
    request: View | str
    model: str
    prompt_positions: int
    reused: int
    follow: bool
    edited: bool


class Model:
    """One language trunk, one detector, and optionally the trained visual selector."""

    def __init__(
        self, proc, trunk, detector, *, delta=None, name="untouched", locator=None
    ):
        if any(
            net.training or any(p.requires_grad for p in net.parameters())
            for net in (trunk, detector, delta)
            if net is not None
        ):
            raise ValueError("Use inference weights only")
        if locator is not None and (
            trunk is not locator.vision.trunk or detector is not locator.detector
        ):
            raise ValueError("The pointer and the writer must share the same backbone")
        self.proc = proc
        self.trunk = trunk
        self.detector = detector
        self.delta = delta
        self.name = name
        self.locator = locator
        self.lock = RLock() if locator is None else locator.lock

    def enabled(self):
        return (
            self.delta.apply_to(self.trunk) if self.delta is not None else nullcontext()
        )

    def stream(self, page=None, *, reuse=True):
        return Session(self, page, reuse=reuse)

    def answer(self, ask, *, page=None, **kw):
        with self.stream(page, reuse=False) as turn:
            return turn.write(ask, **kw)


class Session:
    def __init__(self, model, page=None, *, reuse=True):
        self.model = model
        self.reuse = reuse
        self.closed = False
        self.active = False
        self.history = None
        self.head = None
        self.source = None
        self.document = None
        if page is not None:
            self.open(page)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _check(self):
        if self.closed:
            raise ValueError("Closed visual session")
        if self.active:
            raise RuntimeError("The current reply is still being drawn")

    def close(self):
        with self.model.lock:
            if self.active:
                raise RuntimeError("Finish the reply before closing")
            self.history = self.head = self.source = self.document = None
            self.closed = True

    def forget(self):
        with self.model.lock:
            self._check()
            self.history = None

    @torch.inference_mode()
    def open(self, page):
        """Replacing the page invalidates every earlier representation of it."""
        m = self.model
        with m.lock:
            self._check()
            view = show(m.proc, m.detector, page, prompt.PAGE)
            cache = None
            if self.reuse:
                target = prefix(m.proc, view)
                with m.enabled():
                    y = m.trunk(**input_step(m.trunk, target), use_cache=True)
                cache = Past(target, y.past_key_values)
                if cache.n != cache.keys.get_seq_length():
                    raise ArithmeticError("Incomplete page cache")
            self.head, self.source, self.history, self.document = (
                cache,
                view,
                None,
                None,
            )
            return view

    def replace(self, changes: dict[int, Glyph | None]):
        """Edit the words of a scanned page. Question history is reset on success."""
        with self.model.lock:
            self._check()
            if not self.source or self.source.positions is None:
                raise ValueError("Open a picture before editing detected words")
            source = self.source.positions
            revised = source.render(changes=changes)
            return self.open(layout.Page.take(revised, source.places))

    def request(self, ask, *, typed=False, follow=False):
        m = self.model
        self._check()
        if typed and not isinstance(ask, str):
            raise ValueError("The typed input accepts only text")
        if not typed and not isinstance(ask, View):
            ask = show(m.proc, m.detector, ask, prompt.ASK)
        if follow:
            if self.history is None:
                raise ValueError("No complete response to follow")
            turn = question(m.proc, None, ask)
            target = continued(m.proc.tokenizer, self.history, turn)
            past = self.history if self.reuse else None
        else:
            target = question(m.proc, self.source, ask)
            past = self.head
        return ask, target, past

    @torch.inference_mode()
    def quote(self, ask, *, typed=False, spell=False):
        """Choose original ink with the learned pointer, before optional recognition.

        The pointer uses the shared frozen language stem. No answer tokens or
        assistant update are active while the page locations are chosen.
        """
        m = self.model
        with m.lock:
            self._check()
            if self.source is None or m.locator is None:
                raise ValueError("A page and a trained pointer are required")
            if typed:
                if not isinstance(ask, str):
                    raise ValueError("Expected typed words")
                req = ask
            else:
                view = (
                    ask
                    if isinstance(ask, View)
                    else show(m.proc, m.detector, ask, prompt.ASK)
                )
                req = layout.png(view.picture)
            if self.document is None:
                self.document = m.locator.open(layout.png(self.source.picture))
            match = m.locator.select(self.document, req)["visual"]
            words = m.locator.output(self.document, match, spell=spell)
            packet = Carrier.make(lexicon(), words.original)
            return match, words, packet

    @torch.inference_mode()
    def write(
        self,
        ask,
        *,
        limit=192,
        typed=False,
        follow=False,
        before_feedback: Callable | None = None,
        intervene: Callable | None = None,
        inspect: Callable | None = None,
    ):
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 1024
        ):
            raise ValueError("Use a positive answer limit up to 1024")
        m = self.model
        with m.lock:
            ask, target, past = self.request(ask, typed=typed, follow=follow)
            self.active = True
            try:
                with m.enabled():
                    answer, history = self._generate(
                        target, past, limit, before_feedback, intervene, inspect
                    )
                self.history = history
            finally:
                self.active = False
            return Result(
                answer,
                ask,
                m.name,
                len(target.ids),
                past.n if past else 0,
                follow,
                intervene is not None,
            )

    def _generate(self, target, past, limit, callback, intervene, inspect):
        trunk = self.model.trunk
        step = input_step(trunk, target, past)
        cache = past.attach(target) if past is not None else None
        pen = Surface(before_feedback=callback, intervene=intervene)
        for t in range(limit):
            out = trunk(**step, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            score = network.projector(trunk, out.last_hidden_state[:, -1]).float()
            if inspect is not None:
                inspect(t, score)
            code = pen.step(score[0].cpu().numpy())
            if pen.closed:
                break
            step = network.next_input(
                step["attention_mask"],
                step["position_ids"],
                torch.tensor([[code]], device=trunk.device),
            )
            del out
        answer = pen.finish()
        ready = None
        if (
            answer.complete
            and len(target.ids) + len(answer.feedback) <= prompt.MAX_PREFIX
        ):
            active = prompt.Prompt(target.ids + answer.feedback[:-1], target.planes)
            if len(active.ids) != cache.get_seq_length():
                raise ArithmeticError(
                    "Reply cache crosses the first unconsumed position"
                )
            ready = Past(active, cache if self.reuse else None)
        return answer, ready
