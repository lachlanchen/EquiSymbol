"""Independent questions on one original page. No answer state survives a call."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from .visual_dialogue import lookback, page_path, perception, response, session


@torch.inference_mode()
def _prefix(model, view):
    """Project the page with the writer active, but with no readout position."""
    target = session.prefix(model.proc, view)
    route = lookback.Route(model.update, [target], mute=False)
    # Do not install the normal final-query hook on the image delimiter.
    with model.enabled(), model.update.writer.apply_to(model.trunk):
        source = model.trunk.language_model.layers[lookback.SOURCE]
        hook = source.register_forward_pre_hook(route._capture)
        try:
            y = model.trunk(**session.input_step(model.trunk, target), use_cache=True)
        finally:
            hook.remove()
    head = page_path.Past(target, y.past_key_values, route.memory, ())
    _verify(head)
    return head


def _verify(head):
    if head is not None and (
        head.page is None or head.looks or head.n != head.keys.get_seq_length()
    ):
        raise ArithmeticError("Invalid visual prefix")


@dataclass(frozen=True)
class Page:
    _reader: object
    _line: session.Session
    source: object

    @property
    def prefix_length(self):
        head = self._line.head
        return 0 if head is None else head.n

    def read(self, *parts, sight=False, limit=192, before_feedback=None):
        """Start again at the page boundary. Never append the previous exchange."""
        reader, line = self._reader, self._line
        if not parts:
            raise ValueError("Supply a question")
        with line.model.lock:
            line._check()
            if line.model is not reader.model or line.history is not None:
                raise RuntimeError("Changed the reader or conversation")
            _verify(line.head)
            q = reader.ingest(parts[0]) if len(parts) == 1 else reader.compose(*parts)
            scene = perception.look(reader.camera, q, self.source, sight=sight)
            try:
                turn, view = scene.write(
                    line, limit=limit, before_feedback=before_feedback
                )
                return response.Response(
                    turn, view, dict(line.model.about), getattr(line, "trail", None)
                )
            finally:
                line.forget()
                if hasattr(line, "trail"):
                    line.trail = None
                _verify(line.head)


@contextmanager
def opened(reader, page, *, split=False):
    """Open one independent view within an active reader.

    Default keeps the positioned marks and visual input samples. The experimental
    split also shares the causal prefix on a fitted page reader. Its arithmetic
    can differ from a full prompt. Reopen on a new or edited page.
    """
    if page is None or not isinstance(split, bool):
        raise ValueError("Supply a page and an explicit Boolean reuse policy")
    model = reader.model
    with model.stream(reuse=False) as line:
        with model.lock:
            if split and not isinstance(line, page_path.Session):
                raise ValueError("Split prefixes require the trained page reader")
            source = reader.ingest(page, page=True)
            line.open(source.visual())
            if split:
                line.head = _prefix(model, line.source)
        yield Page(reader, line, source)
