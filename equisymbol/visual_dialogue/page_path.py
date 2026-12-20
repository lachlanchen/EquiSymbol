"""Follow a measured visual path through the standard glyph writer.

The page is optional. Only a session with an attached document installs the
page-specific update. The steps index decisions before spelling, including the
closing one. A cell describes one learned route, not an assertion of correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load

from radial.stream_folio import Folio, Glyph
from . import ink, lookback, prompt, reading, session


@dataclass(frozen=True, slots=True)
class Trail:
    rgb: str
    size: tuple[int, int]
    grid: tuple[int, int]
    weights: np.ndarray

    @classmethod
    def make(cls, source, matrix):
        t, h, w = source.plane.grid
        weights = np.asarray(matrix, dtype="<f4", order="C").copy()
        if (
            t != 1
            or h < 2
            or w < 2
            or h % 2
            or w % 2
            or weights.ndim != 2
            or not len(weights)
            or weights.shape[1] != h * w // 4
            or not np.isfinite(weights).all()
            or weights.min() < 0
            or not np.allclose(weights.sum(1), 1.0, rtol=0, atol=2e-6)
        ):
            raise ValueError("Invalid page grid or visual probabilities")
        weights.setflags(write=False)
        return cls(source.hash, source.picture.size, (h // 2, w // 2), weights)

    @property
    def digest(self):
        return sha256(self.weights).hexdigest()

    def box(self, step, *, pad=0):
        """Bounds on the original RGB image. Round sparse cell edges outwards."""
        if (
            not isinstance(step, int)
            or isinstance(step, bool)
            or not 0 <= step < len(self.weights)
        ):
            raise ValueError("Choose a step in the answer")
        if not isinstance(pad, int) or isinstance(pad, bool) or not 0 <= pad <= 3:
            raise ValueError("Use a border of zero to three cells")
        rows, cols = self.grid
        y, x = divmod(int(self.weights[step].argmax()), cols)
        w, h = self.size
        return (
            max(0, x - pad) * w // cols,
            max(0, y - pad) * h // rows,
            min(w, ((x + 1 + pad) * w + cols - 1) // cols),
            min(h, ((y + 1 + pad) * h + rows - 1) // rows),
        )

    def cut(self, picture, step, *, pad=0):
        """Copy an unlabelled visual mark with no intervening recognition."""
        if picture.size != self.size or ink.visual_hash(picture) != self.rgb:
            raise ValueError("The page has changed")
        cell = Glyph.from_image(picture.crop(self.box(step, pad=pad)))
        return reading.channel(Folio((cell,)))


@dataclass(frozen=True)
class Past(session.Past):
    # The page statistics are immutable across turns and need not be recomputed
    # with a live cache. Uncached replay needs all prior look positions instead.
    page: lookback.Memory | None
    looks: tuple[int, ...]


class Route(lookback.Route):
    def __init__(self, update, target, *, cache=None, replay=()):
        super().__init__(update, [target], mute=False)
        self.replay = replay
        self.cached = cache is not None
        if self.cached:
            if replay or cache.page is None:
                raise ValueError("Missing cached page")
            self.memory = cache.page
            self.partial = self.width - cache.n

    def _capture(self, layer, args):
        if self.cached and not self.history:
            if args[0].shape[1] != self.partial:
                raise ValueError("Unexpected size of the follow-up")
            return
        super()._capture(layer, args)

    def _apply(self, layer, args):
        if self.replay and not self.history:
            # Reconstruct the actual edits to the three deepest blocks, including
            # the earlier final-close predictions. Never treat user text as an edit.
            h = args[0].clone()
            pos = list(self.replay)
            h[:, pos], _ = self.update.look.act(h[:, pos], self.memory)
            args = (h, *args[1:])
        return super()._apply(layer, args)


class Session(session.Session):
    trail = None

    def open(self, page):
        # The already learned letter and image front end is unchanged. Process
        # the whole first request together so it follows the training layout.
        with self.model.lock:
            self._check()
            old = self.reuse
            self.reuse = False
            try:
                view = super().open(page)
                self.trail = None
                return view
            finally:
                self.reuse = old

    def close(self):
        with self.model.lock:
            super().close()
            self.trail = None

    def _generate(self, target, past, limit, callback, intervene, inspect):
        args = target, past, limit, callback, intervene, inspect
        if self.source is None:
            self.trail = None
            return super()._generate(*args)
        if not target.planes or target.planes[0] is not self.source.plane:
            raise ValueError("First plane must be the original source")
        previous = past
        if not self.reuse and self.history is not None:
            prior = self.history
            if target.ids[: prior.n + 1] == prior.content.ids + (prompt.END,):
                previous = prior
        if previous is not None and not isinstance(previous, Past):
            raise ValueError("Missing earlier visual decisions")
        positions = previous.looks if previous else ()
        route = Route(
            self.model.update, target, cache=past, replay=() if past else positions
        )
        with route.apply_to(self.model.trunk):
            answer, ready = super()._generate(*args)
            memory = route.memory if self.reuse else None
        n = len(answer.feedback)
        if len(route.history) != n:
            raise ArithmeticError("Missing or repeated look")
        trail = Trail.make(self.source, route.traces([n])[0])
        if ready is not None:
            start = len(target.ids) - 1
            if start + n != ready.n:
                raise ValueError("Answer path does not end at the last decision")
            ready = Past(
                ready.content,
                ready.keys,
                memory,
                positions + tuple(range(start, start + n)),
            )
        self.trail = trail
        return answer, ready


class Model(session.Model):
    def __init__(self, original, update, *, label, pin):
        if original.delta is not None or original.about.get("edition") != "public":
            raise ValueError("Use the public reader with no other updates")
        if update.training or any(p.requires_grad for p in update.parameters()):
            raise ValueError("Install evaluation weights")
        super().__init__(original.proc, original.trunk, original.detector, name="page")
        self.update = update
        self.lock = original.lock
        n = sum(p.numel() for p in update.parameters())
        self.about = dict(
            original.about,
            model=self.name,
            edition="page",
            adapter=pin,
            page_update=label,
            parameters=original.about["parameters"] + n,
            components={**original.about["components"], "adapter": n},
        )

    def stream(self, page=None, *, reuse=True):
        return Session(self, page, reuse=reuse)


def attach(model, path, *, label, expected):
    """Load exactly one audited update. Use the original reader on requests without a page."""
    raw = Path(path).read_bytes()
    if label not in ("follow", "write") or sha256(raw).hexdigest() != expected:
        raise ValueError("Wrong page-reader update")
    weights = load(raw)
    net = lookback.Update(model.trunk)
    if any(
        v.dtype != torch.float32 or not torch.isfinite(v).all()
        for v in weights.values()
    ):
        raise ValueError("Invalid page-reader state")
    net.load_state_dict(weights, strict=True)
    net = net.eval().requires_grad_(False).to(model.trunk.device)
    return Model(model, net, label=label, pin=expected)
