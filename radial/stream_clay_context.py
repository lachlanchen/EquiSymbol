"""Read an ordered set of clay impressions while leaving every raw crop untouched.

The finite class law is defined on the support of a photographic gallery.
A winning address resolves to an actual example in that gallery, in parallel
with the untouched query. No Unicode font or transliteration is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

from .stream_factor_code import Factors
from .stream_folio import Folio

K = 240
SIDE = 64


def kernel(counts, prior=16.0):
    c = np.asarray(counts, dtype=np.float64)
    if (
        c.ndim != 2
        or c.shape[0] != c.shape[1]
        or not len(c)
        or not np.isfinite(c).all()
        or (c < 0).any()
        or not math.isfinite(prior)
        or prior <= 0
    ):
        raise ValueError("Expected nonnegative pair counts and positive backoff")
    marginal = 1 + c.sum(axis=0)
    joint = c + prior * (marginal / marginal.sum())[None, :]
    joint /= joint.sum()
    return joint / (joint.sum(axis=0, keepdims=True) * joint.sum(axis=1, keepdims=True))


def normal(x):
    x = np.asarray(x, dtype=np.float64)
    z = x.sum(axis=-1, keepdims=True)
    if not np.isfinite(z).all() or (z <= 0).any() or (x < 0).any():
        raise ValueError("Invalid mass")
    return x / z


def probabilities(logits, select, temp):
    z = np.asarray(logits, dtype=np.float64)
    valid = np.asarray(select, dtype=bool)
    if (
        z.ndim != 2
        or z.shape[1:] != valid.shape
        or not valid.any()
        or not np.isfinite(z).all()
        or not math.isfinite(temp)
        or temp <= 0
    ):
        raise ValueError("Incompatible scores or bank")
    z = np.where(valid[None, :], z / temp, -np.inf)
    return normal(np.exp(z - z.max(axis=1, keepdims=True)))


def chains(items):
    """A new line or a clear space between objects separates chains."""
    # Array index j marks a boundary immediately BEFORE the jth impression.
    start = np.ones(len(items), bool)
    for i, (a, b) in enumerate(zip(items, items[1:]), 1):
        if a.box is None or b.box is None:
            raise ValueError("Need camera rectangles")
        start[i] = a.line != b.line or b.box[0] - a.box[2] > (a.box[3] - a.box[1] + b.box[3] - b.box[1])
    return start


def incoming(eyes, starts, pair):
    """Normalized product of incoming messages, independent of the site's own eye."""
    v = np.asarray(eyes, dtype=np.float64)
    boundaries = np.asarray(starts, dtype=bool)
    w = np.asarray(pair, dtype=np.float64)
    if (
        v.ndim != 2
        or w.shape != (v.shape[1], v.shape[1])
        or boundaries.shape != (len(v),)
        or (len(v) and not boundaries[0])
        or (w <= 0).any()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid chain factors")
    v = normal(v)
    pred = np.ones_like(v)
    succ = np.ones_like(v)
    for i in np.flatnonzero(~boundaries):
        new = (pred[i - 1] * v[i - 1]) @ w
        pred[i] = new / new.sum()
    for j in np.flatnonzero(~boundaries)[::-1]:
        new = w @ (v[j] * succ[j])
        succ[j - 1] = new / new.sum()
    return normal(pred * succ)


def exchange(eyes, incoming_tables):
    if len(eyes) != len(incoming_tables):
        raise ValueError("One table per tablet")
    indexes = [i for i, v in enumerate(eyes) if len(v)]
    if len(indexes) < 2:
        raise ValueError("Need a distinct donor")
    result = [np.zeros_like(v) for v in eyes]
    for i, j in zip(indexes, indexes[1:] + indexes[:1]):
        donor = incoming_tables[j]
        result[i] = normal(eyes[i] * donor[np.arange(len(eyes[i])) % len(donor)])
    return result


def crop(photo):
    # Exact grayscale input and a normalized log aspect, with no neighboring glyphs.
    gray = np.asarray(photo.convert("L"))
    h, w = gray.shape
    patch = cv2.resize(
        gray, (SIDE, SIDE), interpolation=cv2.INTER_AREA if min(h, w) > SIDE else cv2.INTER_LINEAR
    )
    return patch, np.float32(math.log(w / h))


def images(cells):
    x = np.zeros((len(cells), 1, SIDE, SIDE), np.uint8)
    ratio = np.empty(len(cells), np.float32)
    for i, item in enumerate(cells):
        x[i, 0], ratio[i] = crop(item.original())
    return x, ratio


def conv(a, b, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.both = nn.Sequential(
            conv(d, d), nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d)
        )

    def forward(self, x):
        return F.silu(self.both(x) + x)


class Eye(nn.Module):
    """Single gray crop -> learned descriptor -> training class logits."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(4, 32, 2),
            Block(32),
            conv(32, 48, 2),
            Block(48),
            conv(48, 80, 2),
            Block(80),
            Block(80),
            conv(80, 128, 2),
            Block(128),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.feature = nn.Sequential(nn.Linear(513, 192, bias=False), nn.BatchNorm1d(192))
        self.head = nn.Linear(192, K)

    def forward(self, x, aspect):
        a = x.float() / 127.5 - 1.0
        near = F.avg_pool2d(a, 3, 1, 1, count_include_pad=False)
        far = F.avg_pool2d(a, 11, 1, 5, count_include_pad=False)
        base = a - a.mean((-1, -2), keepdim=True)
        contrast = base * torch.rsqrt(base.square().mean((-1, -2), keepdim=True) + 0.002)
        view = torch.cat([contrast, (a - near) * 6, (a - far) * 3, base], 1)
        rep = self.body(view.contiguous(memory_format=torch.channels_last)).flatten(1)
        h = self.feature(torch.cat([rep, aspect.reshape(-1, 1).to(rep)], dim=1))
        return self.head(h), F.normalize(h.float(), dim=1)


@torch.inference_mode()
def evaluate(net, pixels, aspect):
    device = next(net.parameters()).device
    result = []
    for i in range(0, len(pixels), 128):
        args = (torch.as_tensor(x[i : i + 128], device=device) for x in (pixels, aspect))
        logits, embed = net(*args)
        result.append((logits.float().cpu().numpy(), embed.cpu().numpy()))
    if not result:
        return np.empty((0, K), np.float32), np.empty((0, 192), np.float32)
    return tuple(np.concatenate(group) for group in zip(*result))


def representatives(labels, features):
    reps = {}
    q = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    if (
        q.ndim != 2
        or labels.shape != (len(q),)
        or not np.isfinite(q).all()
        or (labels < 0).any()
        or (labels >= K).any()
    ):
        raise ValueError("Invalid training feature set")
    for i in np.unique(labels):
        ix = np.flatnonzero(labels == i)
        center = q[ix].mean(0)
        reps[int(i)] = int(ix[np.argmin(((q[ix] - center) ** 2).sum(1))])
    return reps


@dataclass(frozen=True)
class Reading:
    original: Folio
    examples: Folio
    classes: tuple[int, ...]  # 1-based publisher addresses, not Unicode
    packet: bytes
    mass: tuple[float, ...]


class Lexicon:
    def __init__(self, net, priors, temp, power, gallery):
        self.net = net.eval()
        self.gallery = dict(gallery)
        self.active = np.asarray([i in self.gallery for i in range(K)])
        self.temp = temp
        self.power = power
        self.pair = kernel(priors) ** power
        if not self.active.any() or self.pair.shape != (K, K) or not math.isfinite(power):
            raise ValueError("Mismatched sign vocabulary")
        self.code = Factors(K)

    def laws(self, folio):
        logits, _ = evaluate(self.net, *images(folio.cells))
        raw = probabilities(logits, self.active, self.temp)
        evidence = incoming(raw, chains(folio.cells), self.pair)
        return raw, normal(raw * evidence)

    def emit(self, source, law):
        if law.shape != (len(source), K) or not np.allclose(law, normal(law)):
            raise ValueError("Invalid gallery posterior")
        words = tuple(map(int, law.argmax(1)))
        packet = self.code.pack(words)
        recovered = self.code.recover(packet).ids
        if words != recovered:
            raise ValueError("Symbol round trip failed")
        output = Folio(tuple(self.gallery[i].anonymous() for i in recovered))
        return Reading(
            source,
            output,
            tuple(i + 1 for i in recovered),
            packet,
            tuple(float(x[i]) for x, i in zip(law, recovered, strict=True)),
        )

    def read(self, folio, *, context=True):
        raw, paired = self.laws(folio)
        return self.emit(folio, paired if context else raw)


def restore(folder, pin, *, device="cpu"):
    """Private checkpoint with just the eye, the class counts and one training crop per active label."""
    import json
    from pathlib import Path
    from hashlib import sha256
    from safetensors.torch import load
    from .stream_folio import Glyph

    folder = Path(folder)

    def secure(file, key):
        raw = (folder / file).read_bytes()
        if sha256(raw).hexdigest() != key:
            raise ValueError(f"Private reading assets changed: {file}")
        return raw

    spec = json.loads(secure("bank.json", pin))
    if spec["format"] != "clay/v1":
        raise ValueError("Unknown clay lexicon")
    data = load(secure("bank.safetensors", spec["payload"]))
    pair = data.pop("pair").numpy()
    samples = {}
    for k in spec["slots"]:
        t = data.pop("image." + str(k))
        if t.dtype != torch.uint8 or t.ndim != 3 or t.shape[2] != 4:
            raise ValueError("Bad sign record")
        samples[k] = Glyph(t.shape[1], t.shape[0], t.numpy().tobytes())
    net = Eye()
    net.load_state_dict(data, strict=True)
    return Lexicon(
        net.to(device, memory_format=torch.channels_last).eval(),
        pair,
        spec["temperature"],
        spec["power"],
        samples,
    )
