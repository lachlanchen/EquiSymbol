"""Optional complete-shape decisions after a painter has committed to pixels.

Bank order is a digest of the ink itself. The trainable layer receives neither
a name nor a language token. Project only drawings produced by a model.
Source drawings and lifted spans follow the unchanged lossless path.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isqrt
import torch
from torch import nn

from .stream_picture_check import pack
from .stream_page_fill import read_sheet

SIZE = 48_348
BASE = 223
SIDE = 16
AREA = 256
WIDTH = 256


def _integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


def prime(p):
    return _integer(p) and p > 2 and all(p % i for i in range(2, isqrt(p) + 1))


def symbols(n=SIZE, base=BASE):
    """Length four, dimension two over a prime field. May use a prefix."""
    if not prime(base) or not _integer(n) or not 1 <= n <= base * base:
        raise ValueError("Use a prefix of a prime-field code with p > 2")
    rows = torch.arange(n, dtype=torch.long)
    a, b = rows // base, rows % base
    return torch.stack((a, b, (a + b) % base, (a + 2 * b) % base), 1)


def recover(code, *, n=SIZE, base=BASE):
    """Decode at most one substitution OR two declared erasures.

    This does not authenticate a stream. Outside that radius the result can
    be another admissible address. Use an independent file digest as well.
    """
    ids = tuple(code)
    if len(ids) != 4 or any(c is not None and (not _integer(c) or not 0 <= c < base) for c in ids):
        raise ValueError("Require four in-range symbols or None")
    miss = ids.count(None)
    if miss > 2:
        raise ValueError("Too few observed symbols")
    refs = symbols(n, base)
    delta = sum((refs[:, j] != d).int() for j, d in enumerate(ids) if d is not None)
    hits = torch.where(delta * 2 + miss < 3)[0]
    if hits.numel() != 1:
        raise ValueError("No unique address inside the correction radius")
    return int(hits[0])


def mode_score(logits, indices):
    """Add the four matching logits. Normalize only after this operation."""
    if logits.ndim != 3 or indices.ndim != 2 or logits.shape[1] != indices.shape[1]:
        raise ValueError("Align symbols with heads")
    out = logits[:, 0].index_select(1, indices[:, 0])
    for j in range(1, logits.shape[1]):
        out = out + logits[:, j].index_select(1, indices[:, j])
    return out


def check(mark):
    if mark.ndim != 2 or mark.dtype != torch.uint8 or mark.shape[1] != AREA or not len(mark):
        raise ValueError("Require complete 16 by 16 byte stamps")


class Images:
    """One visible row per distinct ink pattern, sorted without text."""

    def __init__(self, tiles):
        check(tiles)
        hashes = tuple(sha256(b.tobytes()).digest() for b in tiles.cpu().numpy())
        if tuple(sorted(set(hashes))) != hashes:
            raise ValueError("Bank is duplicated or out of physical order")
        self.fingerprint = sha256(b"".join(hashes)).hexdigest()
        self.tiles = tiles.contiguous()

    @classmethod
    def compile(cls, source):
        """Return a bank and a map from each source to its physical class."""
        check(source)
        raw = [v.tobytes() for v in source.cpu().numpy()]
        distinct = sorted(set(raw), key=lambda b: sha256(b).digest())
        ranks = {v: i for i, v in enumerate(distinct)}
        order = torch.tensor([ranks[v] for v in raw], device=source.device)
        bank = torch.frombuffer(bytearray(b"".join(distinct)), dtype=torch.uint8).view(-1, AREA)
        item = cls(bank.to(source.device))
        if not torch.equal(item.tiles.index_select(0, order), source):
            raise ArithmeticError("Physical bank did not replay")
        return item, order


class Sharpen(nn.Module):
    """Common 16x16 imager with a full or four-head Gibbs output law."""

    def __init__(self, mode, n=SIZE, base=BASE):
        super().__init__()
        code = symbols(n, base)
        if mode not in ("dense", "compact"):
            raise ValueError("Expected dense or compact")
        self.mode = mode
        self.n = n
        self.base = base
        self.features = nn.Sequential(
            nn.LayerNorm(AREA, eps=1.0e-4),
            nn.Linear(AREA, 768),
            nn.GELU(),
            nn.Linear(768, WIDTH),
            nn.LayerNorm(WIDTH),
        )
        self.head = nn.Linear(WIDTH, n if mode == "dense" else base * 4)
        if mode == "compact":
            # The sum of four independent, half-scale logits has the initial
            # marginal variance of a single dense logit.
            with torch.no_grad():
                self.head.weight.mul_(0.5)
                self.head.bias.mul_(0.5)
        self.register_buffer("code", code if mode == "compact" else None, persistent=False)

    def sizes(self):
        return {
            k: sum(p.numel() for p in m.parameters())
            for k, m in (("features", self.features), ("classifier", self.head), ("total", self))
        }

    def forward(self, x):
        check(x)
        vec = self.features(x.float() * (1 / 255.0))
        scores = self.head(vec).float()
        if self.mode == "dense":
            return scores
        return mode_score(scores.view(-1, 4, self.base), self.code)

    def probabilities(self, x):
        return self(x).log_softmax(-1)


@dataclass(frozen=True)
class Impression:
    original: bytes
    printed: bytes
    logp: tuple[float, ...]
    addresses: tuple[int, ...]


class Printer:
    """Projection is opt-in. The original image always accompanies the result."""

    def __init__(self, model, pictures):
        if (
            model.training
            or model.n != len(pictures.tiles)
            or next(model.parameters()).device != pictures.tiles.device
        ):
            raise ValueError("A matching frozen model and picture bank are required")
        self.model = model
        self.pictures = pictures

    @torch.inference_mode()
    def apply(self, sheet: bytes):
        marks = read_sheet(sheet).reshape(-1, AREA)
        codes = []
        probs = []
        gallery = self.pictures.tiles
        for part in marks.split(128):
            logp = self.model.probabilities(part.to(gallery.device))
            value, key = logp.max(1)
            if not torch.isfinite(value).all():
                raise ArithmeticError("Nonfinite impression score")
            codes.append(key.cpu())
            probs.extend(value.tolist())
        ids = torch.cat(codes)
        selected = gallery.index_select(0, ids.to(gallery.device)).cpu()
        result = pack(selected[None])
        if not torch.equal(read_sheet(result).reshape(-1, AREA), selected):
            raise ArithmeticError("Inconsistent bitmap")
        return Impression(sheet, result, tuple(probs), tuple(ids.tolist()))
