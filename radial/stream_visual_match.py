"""Compare a visual query with earlier drawings inside native causal attention.

The handwriting channel terminates at the editable 128+14 intermediate
coordinates. No character inventory or recognized text is used.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Optional

from safetensors.torch import load as load_tensors
import torch
from torch import nn
from torch.nn import functional as F

from .stream_brush import Brush
from .stream_interleaved import Occurrences
from .stream_mix_decode import Prompt
from .stream_affinity import Matched

OLD = 512
NEW = 128
STYLE = 14
SENSOR = NEW + STYLE
CHANNELS = OLD + SENSOR
RULES = ("original", "practice", "brush", "calibrated", "joint")


class InkStem(nn.Module):
    """Features of the frozen camera without the alphabet, atoms or address buffers."""

    def __init__(self):
        super().__init__()
        # Reuse the geometry without instantiating a full classifier.
        net = Brush(2)
        self.stem, self.style, self.feature, self.scale = net.stem, net.style, net.feature, net.scale

    features = Brush.features

    @torch.inference_mode()
    def forward(self, tiles):
        if tiles.ndim != 3 or tiles.shape[1:] != (48, 48) or tiles.dtype != torch.uint8:
            raise ValueError("Expected 48px input ink")
        x = tiles[:, None].float() / 255.0
        z, style = self.features(x)
        return torch.cat((z, style), -1).masked_fill(~tiles.ne(0).flatten(1).any(1, keepdim=True), 0.0)

    @classmethod
    def load(cls, path, digest, device="cpu"):
        blob = Path(path).read_bytes()
        if not digest or sha256(blob).hexdigest() != digest:
            raise ValueError("Damaged visual feature weights")
        model = cls()
        weights = load_tensors(blob)
        if any(k in weights for k in ("atoms", "names")):
            raise ValueError("Received a reading dictionary")
        model.load_state_dict(weights, strict=True)
        return model.to(device).eval().requires_grad_(False)


def unit(x):
    return F.normalize(x.float(), dim=-1)


def features(q, k, identical, extra):
    """Symmetric features for Q queries and K keys, shape [batch,Q,K,12]."""
    if q.ndim != 3 or k.ndim != 3 or q.size(0) != k.size(0) or q.size(-1) != k.size(-1):
        raise ValueError("Mismatched visual batches")
    if q.size(-1) not in ((CHANNELS,) if extra else (OLD, CHANNELS)):
        raise ValueError("Unexpected visual width")
    if identical.shape != (len(q), q.size(1), k.size(1)) or identical.dtype != torch.bool:
        raise ValueError("Expected a matrix of physical identity indicators")

    def views(a):
        return unit(a[:, :, :OLD].unflatten(-1, (4, -1))).transpose(1, 2)

    cross = views(q) @ views(k).transpose(-2, -1)
    mean = cross.mean(1)
    base = torch.cat(
        (cross.permute(0, 2, 3, 1), mean.unsqueeze(-1), identical.unsqueeze(-1).float()), -1
    )
    if not extra:
        return F.pad(base, (0, 6))

    def projection(x):
        v = x[:, :, OLD : OLD + NEW]
        raw = x[:, :, OLD + NEW :]
        style = raw.softmax(-1).masked_fill(~raw.ne(0).any(-1, keepdim=True), 0)
        return v, style, style.amax(dim=-1)

    a, sa, pa = projection(q)
    b, sb, pb = projection(k)
    match = [unit(a[:, :, :w]) @ unit(b[:, :, :w]).transpose(1, 2) for w in (32, 64, 128)]
    match.extend(
        (
            sa @ sb.transpose(1, 2),
            torch.minimum(pa[:, :, None], pb[:, None]),
            torch.maximum(pa[:, :, None], pb[:, None]),
        )
    )
    return torch.cat((base, torch.stack(match, -1)), dim=-1)


class Compatibility(nn.Module):
    """A scalar log weight relative to the option of consulting no previous sign."""

    def __init__(self, extra):
        super().__init__()
        self.extra = bool(extra)
        self.layers = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, q, k, same):
        with torch.autocast(q.device.type, enabled=False):
            x = features(q.float(), k.float(), same, self.extra)
            return self.layers(x).squeeze(-1)

    @classmethod
    def load(cls, path, digest, extra, device="cpu"):
        blob = Path(path).read_bytes()
        if not digest or sha256(blob).hexdigest() != digest:
            raise ValueError("Damaged comparator")
        net = cls(extra)
        net.load_state_dict(load_tensors(blob), strict=True)
        return net.to(device).eval().requires_grad_(False)


@dataclass
class VisualMemory(Occurrences):
    coordinates: Optional[torch.Tensor]
    compare: Compatibility

    def retrieval(self):
        """One row per image occurrence, the final column is the null action."""
        shape = self.features
        if self.compare.extra:
            if self.coordinates is None or self.coordinates.shape != (*shape.shape[:2], SENSOR):
                raise ValueError("Missing brush activations")
            shape = torch.cat((shape, self.coordinates), -1)
        z = shape.gather(1, self.objects[:, :, None].expand(-1, -1, shape.size(-1)))
        same = self.objects[:, :, None] == self.objects[:, None, :]
        scores = self.compare(z, z, same)
        earlier = self.index[:, None, :] < self.index[:, :, None]
        known = self.present & z[:, :, :OLD].ne(0).any(-1)
        valid = known[:, None, :] & known[:, :, None] & earlier
        return F.pad(scores.masked_fill(~valid, -torch.inf), (0, 1)).softmax(-1)

    def cues(self):
        w = self.retrieval()[:, :, :-1]
        m = w.size(1)
        # Use exactly the original offsets; a positively shifted value cannot
        # contribute if it is at or after the position doing the retrieval.
        shifted = F.pad(w, (2, 2)).unfold(-1, m, 1)
        allowed = self.present[:, None, :] & (self.index[:, None, :] < self.index[:, :, None])
        return (shifted * allowed[:, :, None, :]).reshape(len(w), m * 5, m)


def prompt(bound, device, ordinary, rule, *, comparison=None, net=None):
    """Insert one comparison. All branches share original word and image content."""
    if rule not in RULES or ordinary.ndim != 2 or ordinary.size(1) != OLD:
        raise ValueError("Unknown comparison or source")
    if rule == "original":
        return Prompt.from_bound(bound, device, ordinary)
    if rule == "calibrated":
        if comparison is not None or net is None or net.extra:
            raise ValueError("Calibrated accepts original features alone")
        p = Prompt.from_bound(bound, device, ordinary)
        occ = p.occurrences
        return Prompt(
            p.tokens,
            p.lengths,
            VisualMemory(occ.index, occ.present, occ.objects, occ.features, None, net),
        )
    dim = OLD if rule == "practice" else SENSOR
    if comparison is None or comparison.shape != (len(ordinary), dim):
        raise ValueError("Incompatible second visual view")
    p = Prompt.from_bound(bound, device, torch.cat((ordinary, comparison), dim=-1))
    occ = p.occurrences
    v = occ.features[:, :, :OLD].contiguous()
    aux = occ.features[:, :, OLD:].contiguous()
    info = (occ.index, occ.present, occ.objects, v)
    if rule == "joint":
        if net is None or not net.extra:
            raise ValueError("Expected the joint comparator")
        a = VisualMemory(*info, aux, net)
    else:
        a = Matched(*info, aux if rule == "practice" else aux[:, :, :NEW])
    return Prompt(p.tokens, p.lengths, a)
