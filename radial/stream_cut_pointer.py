"""Use estimated readings to find answer marks while preserving the entire field of view."""

from __future__ import annotations

import numpy as np
import torch

from . import stream_passage_pointer as original
from . import stream_pointer_vision as sight
from .stream_image_pointer import Page


def resolve_exact(joint, alphabet, cells, index, observations):
    """Only a reversible pixel address can replace an estimated letter. No name metadata."""
    if not len(index) or len(observations) != len(index) or index.min() <= 0 or index.max() > len(cells):
        raise ValueError("Expected a one-based physical address for each observation")
    names = {c: i for i, c in enumerate(alphabet)}
    if len(names) != len(alphabet) or len(names) > 65536:
        raise ValueError("Ambiguous alphabet")
    lookup = np.asarray([-1] + [names.get(joint.known(g), -1) for g in cells], dtype=np.int32)
    values = lookup[index]
    sure = values >= 0
    result = observations.copy()
    result["value"][sure] = values[sure]
    result["confidence"][sure] = 1
    result["second"][sure] = 0
    return result


class Anchored(original.Reader):
    @torch.inference_mode()
    def observe(self, pairs, *, verify=False):
        if not 1 <= len(pairs) <= 32:
            raise ValueError("Use one to 32 visual requests")
        with self.lock:
            cells, index, sizes = original.table(pairs)
            bank = sight.ink_bank(self.eye, cells).to(self.eye.device)
            measurements = sight.estimate(self.eye, bank, index, sizes)
            exact = resolve_exact(self.joint, self.eye.alphabet, cells, index, measurements)
            shape = (len(pairs), max(len(q) + len(p) for q, p in pairs))
            source = np.zeros(shape, dtype=np.int32)
            layout = np.zeros((*shape, sight.AUX), dtype=np.uint8)
            seen = []
            pos = 0
            for j, (q, p) in enumerate(pairs):
                n = len(q)
                m = n + len(p)
                keys = index[pos : pos + m]
                raw = exact[pos : pos + m]
                text = sight.spell(self.eye.alphabet, raw)
                source[j, :m] = keys
                layout[j, :m] = sight.local(keys, raw, text, n)
                seen.append((text[:n], text[n:]))
                pos += m
            device = self.eye.device
            attention, windows, missing = original.maps(
                seen, self.arm, self.net, self.alphabet, shape, device, verify
            )
            features = Page(
                torch.from_numpy(source).to(device),
                torch.from_numpy(layout).to(device),
                attention,
                torch.tensor(sizes, device=device).view(-1, 2),
            )
            return original.Measurement(features, bank, tuple(seen), windows, missing)


def adapt(reader, eye, *, anchors=False):
    """Reuse one frozen backbone, selector and lock."""
    if (
        reader.eye.device != eye.device
        or reader.eye.alphabet != eye.alphabet
        or not torch.equal(reader.eye.bank, eye.bank)
    ):
        raise ValueError("Require identical reference directions, alphabet and inference device")
    cls = Anchored if anchors else original.Reader
    other = cls(reader.joint, eye, reader.layer, reader.net, reader.alphabet)
    other.lock = reader.lock
    return other
