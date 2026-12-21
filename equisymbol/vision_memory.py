"""Page-local visual encoder reuse for independent questions.

The session owns the visual tensors. It never keeps a question, reply or causal
prefix. The original trunk, its submodules and its methods remain unchanged.
"""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from . import on_page
from .visual_dialogue import flow, live_layer


class Features:
    """Keep the first picture only. Even a cache hit checks its complete input."""

    def __init__(self, trunk, policy):
        if policy not in ("together", "separate"):
            raise ValueError("Expected together or separate")
        if (
            trunk.training
            or trunk.visual.training
            or any(v.requires_grad for v in trunk.visual.parameters())
        ):
            raise ValueError("Only a frozen visual encoder can be shared")
        self.encoder = trunk.get_image_features
        self.policy = policy
        self.cached = None
        self.calls = self.pages = self.questions = self.hits = 0
        self.diagnostic = None

    @property
    def retained(self):
        if self.cached is None:
            return 0
        x, g, encoded = self.cached
        return sum(
            t.numel() * t.element_size() for t in (x, g, *encoded[0], *encoded[1])
        )

    def stats(self):
        if self.pages + self.hits != self.calls:
            raise ArithmeticError("Incomplete visual requests")
        return dict(
            calls=self.calls,
            pages=self.pages,
            hits=self.hits,
            questions=self.questions,
            retained=self.retained,
        )

    @torch.no_grad()
    def encode(self, pixel_values, image_grid_thw):
        x, g = pixel_values, image_grid_thw
        if self.encoder is None:
            raise RuntimeError("Closed visual memory")
        if (
            g.ndim != 2
            or g.shape[1] != 3
            or len(g) not in (1, 2)
            or x.ndim != 2
            or g.dtype != torch.long
        ):
            raise ValueError("Expected page and optional pictured question")
        n = g[:1].prod().item()
        if n <= 0 or (n != len(x) if len(g) == 1 else n >= len(x)):
            raise ValueError("Incomplete page")
        self.calls += 1
        self.questions += len(g) - 1
        if len(g) == 2 and self.policy == "together":
            self.pages += 1
            return self.encoder(x, g)
        page = x[:n]
        grid = g[:1]
        if self.cached is None:
            self.pages += 1
            top, lower = self.encoder(page, grid)
            if (
                len(top) != 1
                or top[0].shape[0] * 4 != n
                or any(y.shape != top[0].shape for y in lower)
            ):
                raise ArithmeticError("Unexpected image feature shapes")
            # Own an independent copy of the input key. A view could keep the question.
            self.cached = page.clone(), grid.clone(), ((top[0],), tuple(lower))
        else:
            a, b, _ = self.cached
            if (
                page.dtype != a.dtype
                or page.device != a.device
                or grid.device != b.device
                or not torch.equal(b, grid)
                or not torch.equal(a, page)
            ):
                raise ValueError("Changed page input. Reopen the page.")
            self.hits += 1
        top, lower = self.cached[2]
        if len(g) == 1:
            return top, list(lower)
        other, residuals = self.encoder(x[n:], g[1:])
        if len(other) != 1 or len(other[0]) * 4 != len(x) - n:
            raise ArithmeticError("Unexpected question shape")
        combined = (
            top + tuple(other),
            [torch.cat((u, v), dim=0) for u, v in zip(lower, residuals, strict=True)],
        )
        if self.diagnostic is not None:
            self.diagnostic(combined, self.encoder(x, g))
        return combined

    def close(self):
        self.cached = None
        self.encoder = None
        self.diagnostic = None


class _Line(live_layer.Line):
    def __init__(self, model, policy):
        super().__init__(model, reuse=False)
        self.features = Features(model.trunk, policy)
        # A private top-level forward with the same submodules lets us change
        # just the image boundary. No weight copy and no patch on the model.
        view = copy(model.trunk)
        view.get_image_features = self.features.encode
        self.local = SimpleNamespace(
            model=SimpleNamespace(trunk=view, program=model.document)
        )

    def _draw(self, target, past, limit, callback, inspect):
        if past is not None or self.head is not None or self.reuse:
            raise ValueError("A page memory cannot continue a conversation")
        return flow.Line._draw(self.local, target, None, limit, callback, inspect)

    def close(self):
        with self.model.lock:
            super().close()
            self.features.close()
            self.local = None


@dataclass(frozen=True)
class Page(on_page.Page):
    def usage(self):
        with self._line.model.lock:
            self._line._check()
            return self._line.features.stats()


@contextmanager
def opened(reader, page, *, policy="together"):
    """Open one immutable page for independent typed or pictured requests.

    With 'together', an input with two pictures keeps the joint visual pass.
    'separate' is experimental. Separating pictures can alter finite-precision
    features even though no attention flows between them inside the encoder.
    """
    model = reader.model
    if page is None or not isinstance(model, live_layer.Reader):
        raise ValueError("Use the page reader in replay mode and supply a page")
    with model.lock:
        # Run the stock checks on the actual model and its device.
        with model.stream(reuse=False):
            line = _Line(model, policy)
    with line:
        with model.lock:
            source = reader.ingest(page, page=True)
            line.open(source.visual())
        yield Page(reader, line, source)
