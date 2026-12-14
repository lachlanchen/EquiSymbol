"""Insert unlabelled images at the input of the native language transformer.

A run stores the original pictures even when a slot count vanishes or a language
projection is clipped. No decoder can recreate a discarded image from its address.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence
from .stream_batch import Parallel, Prompt
from .stream_codec import START, END, USER, ASSISTANT, LIMIT
from .stream_expansion import directions, GROUP
from .stream_factor_code import VisualChannel
from .stream_folio import Folio
from .stream_optical_words import OpticalReader
from .stream_reading_layer import LENGTH


@dataclass(frozen=True)
class Run:
    pictures: Folio
    counts: tuple[int, ...]
    top: tuple[int, ...]
    mean: torch.Tensor

    def __post_init__(self):
        if not isinstance(self.pictures, Folio) or len(self.pictures) != len(self.counts):
            raise ValueError("Keep all original positions")
        if any(
            not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= GROUP for n in self.counts
        ) or sum(self.counts) != len(self.top):
            raise ValueError("Inconsistent expansion")
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < LIMIT for i in self.top):
            raise ValueError("Public content addresses only")
        if self.mean.ndim != 2 or len(self.mean) != len(self.top) or self.mean.requires_grad:
            raise ValueError("One frozen embedding per active slot")

    def owners(self):
        return tuple((i, j) for i, n in enumerate(self.counts) for j in range(n))


class Lens:
    """The inputs to the learned pass contain only raster observations."""

    def __init__(self, eye, reader, table):
        if eye.training or reader.training or reader.mode != "tied" or table.requires_grad:
            raise ValueError("Use a frozen camera, aligned reader and dictionary")
        self.eye = eye
        self.reader = reader
        self.table = table[:LIMIT].float()
        self.directions = directions(table)
        self.device = table.device

    @torch.inference_mode()
    def blocks(self, data):
        ink = pad_sequence(data, batch_first=True).to(self.device)
        n = torch.tensor([len(x) for x in data], device=self.device)
        keep = torch.arange(ink.size(1), device=self.device) < n[:, None]
        counts, idx, scores = self.reader(ink, keep, self.directions)
        if not torch.isfinite(scores).all() or scores.size(-1) != LIMIT:
            raise ArithmeticError("Invalid slot distribution")
        means = scores.float().softmax(-1) @ self.table
        top = scores.argmax(-1)
        size = counts.sum(1).tolist()
        assert sum(size) == len(idx)
        return [
            (c[: len(row)], key.tolist(), m)
            for row, c, key, m in zip(
                data, counts.tolist(), top.split(size), means.split(size), strict=True
            )
        ]

    @torch.inference_mode()
    def observe(self, sheets):
        bare = tuple(sheet.strip_labels() for sheet in sheets)
        if any(not len(x) for x in bare):
            raise ValueError("Use nonempty fields")
        if not bare:
            return []
        # Only the optical feature extractor is shared with the character reader.
        data = OpticalReader.observe(SimpleNamespace(camera=self.eye), bare)
        parts = [(j, x[k : k + LENGTH]) for j, x in enumerate(data) for k in range(0, len(x), LENGTH)]
        results = [[] for _ in bare]
        for i in range(0, len(parts), 8):
            packet = parts[i : i + 8]
            values = self.blocks([x for j, x in packet])
            for (j, _), v in zip(packet, values, strict=True):
                results[j].append(v)
        return [
            Run(
                sheet,
                tuple(x for c, _, _ in block for x in c),
                tuple(x for _, k, _ in block for x in k),
                torch.cat([mean for _, _, mean in block], 0),
            )
            for sheet, block in zip(bare, results, strict=True)
        ]


@dataclass(frozen=True)
class Insert:
    left: int
    vectors: torch.Tensor


@dataclass(frozen=True)
class Request:
    prompt: Prompt
    clips: tuple[Insert, ...]
    lost: int

    @classmethod
    def assemble(cls, fields, codec, method, limit, context=1024):
        if (
            method not in ("hard", "mean")
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
            or limit + 4 > context
        ):
            raise ValueError("Invalid projection or generation budget")
        ids = []
        clips = []
        for f in fields:
            if isinstance(f, str):
                words = codec.encode(f)
                if any(k >= LIMIT for k in words):
                    raise ValueError("Invalid content")
                ids.extend(words)
            elif isinstance(f, Run):
                if method == "hard":
                    ids.extend(f.top)
                else:
                    # A row of zero indices reserves positions for the packed batch.
                    # All those embeddings are overwritten before the first layer.
                    clips.append((len(ids), f.mean))
                    ids.extend([0] * len(f.mean))
            else:
                raise TypeError("Expected a text fragment or visual run")
        lost = max(0, len(ids) + 4 + limit - context)
        x = []
        for k, v in clips:
            n = max(0, lost - k)
            if n < len(v):
                x.append(Insert(2 + max(0, k - lost), v[n:]))
        return cls(Prompt.make((START, USER, *ids[lost:], END, ASSISTANT)), tuple(x), lost)


class VisualDecoder(Parallel):
    """Native packed decoding with the original attention, caches and greedy stopping."""

    def __init__(self, net, codec, alphabet):
        super().__init__(net, codec, channel=VisualChannel(alphabet))
        self._pending = None

    def embed(self, ids):
        if self._pending is None:
            return super().embed(ids)
        packet = self._pending
        self._pending = None
        x = super().embed(ids)
        for i, r in enumerate(packet):
            leftpad = ids.shape[1] - len(r.prompt.ids)
            start = 2
            end = len(r.prompt.ids) - 2
            for insert in r.clips:
                pos = insert.left
                v = insert.vectors
                if pos < start or pos + len(v) > end or v.ndim != 2 or v.size(-1) != x.size(-1):
                    raise ValueError("Visual vectors must stay inside their content")
                x[i, leftpad + pos : leftpad + pos + len(v)] = v.to(x.device, x.dtype)
                start = pos + len(v)
        return x

    @torch.inference_mode()
    def group(self, requests, limit):
        if self._pending is not None or not requests:
            raise ValueError("Use an independent nonempty batch")
        if any(len(r.prompt.ids) + limit > self.model.cfg.context for r in requests):
            raise ValueError("Long request")
        self._pending = requests
        try:
            out = super().many([r.prompt for r in requests], limit=limit, wire=False)
            # The final action is displayed even if no further feedback is needed.
            for reply in out:
                if self.channel.alphabet.feedback(reply.ids[-1]) != reply.ids[-1]:
                    raise ArithmeticError("Terminal glyph changed")
            return out
        finally:
            self._pending = None
