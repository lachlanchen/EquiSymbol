"""A variable-width, multi-view visual index and a low-latency one-view lookup."""

from __future__ import annotations
from itertools import chain
import torch
import numpy as np

from .alphabet import Alignment, _batch, _best, _masks
from .graph_lookup import Lookup


def _signature(net):
    if any(m.training for m in net.modules()):
        raise ValueError("Use a fixed evaluation model")
    ts = list(chain(net.parameters(), net.buffers()))
    if not ts or any(t.is_inference() for t in ts):
        raise ValueError("Restore a normal model before building an index")
    return tuple((id(t), t._version, t.device, t.dtype) for t in ts)


def _encode(net, items, batch):
    """One evaluation per distinct observed shape. No source names enter."""
    mapping = {}
    order = [mapping.setdefault(item, len(mapping)) for item in items]
    raw = list(mapping)
    device = next(net.parameters()).device
    vec = []
    with torch.autocast(device_type=device.type, enabled=False):
        for j in range(0, len(raw), batch):
            a = np.frombuffer(b"".join(raw[j : j + batch]), np.uint8).reshape(-1, 32, 32)
            z = net(torch.tensor(a, dtype=torch.float32, device=device) / 255.0)
            if z.ndim != 2 or z.shape[0] != len(a) or not z.shape[1] or not z.is_floating_point():
                raise ValueError("A floating vector is required per image")
            vec.append(z.float())
    codes = torch.cat(vec)
    if not bool(((codes.norm(dim=1) - 1).abs() < 1e-4).all()):
        raise ValueError("Expected finite unit vectors")
    return codes[order]


def optical(net, keys, *, batch=256, graph=False, half=False):
    """One nearest row per nonblank device mask. No rejection or naming.

    The caller supplies a frozen evaluation net that accepts normalized
    masks. Do not update its parameters or buffers after capture. Half
    precision expects an already converted encoder, never half keys.
    """
    if any(m.training for m in net.modules()):
        raise ValueError("Use an evaluation encoder")
    if not isinstance(half, bool) or not isinstance(graph, bool):
        raise TypeError("Expected boolean precision and graph options")
    dtype = torch.float16 if half else torch.float32
    if next(net.parameters()).dtype != dtype:
        raise ValueError("Convert the encoder to the indicated precision")

    def describe(x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return net(x.to(dtype=dtype) / 255.0)

    return Lookup(describe, keys, batch=batch, graph=graph)


class VisualIndex:
    """Use a fixed unit-vector encoder on unnamed 32 by 32 ink masks.

    Each column is an address. More views can help without expanding the
    answer space. A blank in an alternate denotes a missing view.
    """

    @torch.inference_mode()
    def __init__(self, net, reference, *alternates, batch=256):
        _batch(batch)
        if len(alternates) > 15:
            raise ValueError("Supply at most 16 parallel tapes")
        self._state = _signature(net)
        self.encoder = net
        self.references = (reference, *alternates)
        base = _masks(reference)
        self.slots = tuple(k for k, m in enumerate(base) if m is not None)
        if not self.slots:
            raise ValueError("The reference has no ink")
        use = []
        visible = []
        for ref in self.references:
            row = base if ref is reference else _masks(ref)
            if len(row) != len(base) or any(a is None and b is not None for a, b in zip(base, row)):
                raise ValueError("View is misaligned")
            use.extend(row[k] if row[k] is not None else base[k] for k in self.slots)
            visible.append([row[k] is not None for k in self.slots])
        self._vectors = _encode(net, use, batch).reshape(len(visible), len(self.slots), -1)
        self._ok = torch.tensor(visible, device=self._vectors.device, dtype=torch.bool)
        self._check()

    @property
    def vector_bytes(self):
        return self._vectors.numel() * self._vectors.element_size()

    def _check(self):
        if _signature(self.encoder) != self._state:
            raise ValueError("Encoder changed. Rebuild the index.")

    def lookup(self, *, batch=256, graph=False):
        """Return a scorer over self.slots in their original order."""
        self._check()
        if len(self.references) != 1:
            raise ValueError("The fast path uses a single reference tape")
        return optical(self.encoder, self._vectors[0], batch=_batch(batch), graph=graph)

    @torch.inference_mode()
    def align(self, tape, *, batch=256, chunk=4096):
        _batch(batch)
        if not isinstance(chunk, int) or isinstance(chunk, bool) or not 1 <= chunk <= 16384:
            raise ValueError("Use one to 16384 keys per block")
        self._check()
        ms = _masks(tape)
        ids = [j for j, x in enumerate(ms) if x is not None]
        rows = [None] * len(ms)
        if ids:
            v = _encode(self.encoder, [ms[j] for j in ids], batch)
            cap = 4194304
            step = min(
                batch,
                max(1, cap // (len(self.references) * min(chunk, len(self.slots)))),
                max(1, cap // (2 * len(self.slots) // chunk + 2)),
            )
            for j in range(0, len(v), step):
                hits = _best(v[j : j + step], self._vectors, self._ok, self.slots, False, chunk)
                for i, h in zip(ids[j : j + step], hits, strict=True):
                    rows[i] = h
        self._check()
        return Alignment(tape, self.references, tuple(rows))
