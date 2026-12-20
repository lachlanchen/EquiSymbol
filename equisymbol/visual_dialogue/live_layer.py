"""Recurrent replay with one live, variable-size view of the page.

Only one layer must see the current visual memory. Call it normally, including
its pre-hook. There is no document tensor or dialogue cache in a CUDA graph.
The same session classes still own prefix processing, feedback and history.
"""

from __future__ import annotations

import torch
from . import flow, lookback, page_path, session


class Program:
    """Transient buffers holding one decision, with a cut before and after LOOK."""

    def __init__(self, trunk):
        self.trunk = trunk
        self.layers = trunk.language_model.layers
        self.cut = lookback.LOOK
        if not lookback.SOURCE < self.cut < len(self.layers) - 1:
            raise ValueError("Expected a downstream layer inside the text stack")
        self.token = torch.zeros((1, 1), device=trunk.device, dtype=torch.long)
        self.pos = torch.zeros((3, 1, 1), device=trunk.device, dtype=torch.long)
        self.blocks = []
        self.keep = []
        if trunk.device.type == "cuda":
            stream = torch.cuda.Stream(device=trunk.device)
            stream.wait_stream(torch.cuda.current_stream(trunk.device))
            with torch.cuda.stream(stream):
                self._build(stream)
            stream.synchronize()

    def _build(self, stream):
        m = self.trunk.language_model

        def capture(fn):
            for _ in range(3):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                out = fn()
            finally:
                graph.capture_end()
            self.keep.append(out)
            graph.replay()
            return graph, out

        def begin():
            x = m.embed_tokens(self.token)
            return x, m.rotary_emb(x, self.pos)

        self.first, (x, self.angle) = capture(begin)
        self.project, parts = capture(lambda: flow.split(self.layers[0], x, self.angle))
        for i, layer in enumerate(self.layers):
            if i == self.cut:
                # Save the graph-owned input and allocate a disjoint landing
                # buffer. Only the current call can fill it with page content.
                self.left = x
                x = self.right = torch.zeros_like(x)
                self.resume, parts = capture(
                    lambda x=x, i=i: flow.split(self.layers[i + 1], x, self.angle)
                )
                self.blocks.append(None)
                continue
            block = torch.zeros_like(x)

            def finish(x=x, i=i, layer=layer, block=block):
                y = flow.join(layer, x, block)
                if i + 1 == self.cut:
                    return y, None
                if i + 1 == len(self.layers):
                    return y, flow.last(self.trunk, y)
                return y, flow.split(self.layers[i + 1], y, self.angle)

            graph, out = capture(finish)
            self.blocks.append((parts, block, graph))
            x, parts = out
        self.decision = parts

    def _look(self, x, angle, cache):
        # Qwen3-VL uses the passed position embeddings and appends one key
        # and value to this layer's dynamic cache. No padding is present.
        return self.layers[self.cut](
            x, position_embeddings=angle, past_key_values=cache, use_cache=True
        )

    def __call__(self, cache, code):
        self.token.fill_(code)
        self.pos.add_(1)
        if not self.blocks:
            m = self.trunk.language_model
            x = m.embed_tokens(self.token)
            angle = m.rotary_emb(x, self.pos)
            for i, layer in enumerate(self.layers):
                if i == self.cut:
                    x = self._look(x, angle, cache)
                else:
                    pieces = flow.split(layer, x, angle)
                    x = flow.join(layer, x, flow.attend(layer, pieces, cache))
            return flow.last(self.trunk, x)
        self.first.replay()
        self.project.replay()
        for layer, part in zip(self.layers, self.blocks, strict=True):
            if part is None:
                self.right.copy_(self._look(self.left, self.angle, cache))
                self.resume.replay()
            else:
                pieces, buffer, done = part
                buffer.copy_(flow.attend(layer, pieces, cache))
                done.replay()
        return self.decision


class Line(page_path.Session, flow.Line):
    """The page session owns the hook. The fast line owns the decision loop."""

    def _draw(self, *args):
        if self.source is None:
            return super()._draw(*args)
        # Session.write holds the shared reentrant lock. In particular a
        # second tab never observes this temporary selection.
        owner = self.model
        prior = owner.program
        try:
            owner.program = owner.document
            return super()._draw(*args)
        finally:
            owner.program = prior


class Reader(flow.Reader):
    """One evaluation-only page reader with shared trunk and isolated histories."""

    @torch.inference_mode()
    def __init__(self, owner):
        if type(owner) is not page_path.Model:
            raise ValueError("Wrap the fitted public page reader")
        plain = session.Model(owner.proc, owner.trunk, owner.detector, name=owner.name)
        plain.lock = owner.lock
        plain.about = owner.about
        super().__init__(plain)
        self.update = owner.update
        self._fixed = self.update
        with self.lock, self.update.writer.apply_to(self.trunk):
            self.document = Program(self.trunk)
        self.about.update(
            continuation="live page CUDA"
            if self.trunk.device.type == "cuda"
            else "live page CPU"
        )

    def stream(self, page=None, *, reuse=True):
        if (
            self.trunk is not self._trunk
            or self.delta is not self._update
            or self._device != self.trunk.device
            or self.update is not self._fixed
            or self.update.training
        ):
            raise ValueError("Recreate replay after changing the reader")
        return Line(self, page, reuse=reuse)
