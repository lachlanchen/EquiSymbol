"""Did the pictured passage support the proposed quotation?

The native 12-block interval reader computes a single proposal. Pool its
states at three depths, using the original multiplicity of the visual
groups. A decision can withhold the whole proposal but cannot edit it.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from . import quote_or_silence as old
from .phrase_execution import Execution, layout

TAPS = (4, 8, 12)
PARTS = 4 * len(TAPS)
VECTOR = PARTS * old.D + 1
DEFAULT = old.ROOT / ".local" / "stream-v1" / "paired-support"
NAME = "release.json"


def pools(layers, weights):
    """Question, proposed interval, all other passage marks, plus summary."""
    with torch.autocast("cuda", enabled=False):
        norm = weights.float() / weights.float().sum(-1, keepdim=True).clamp_min(1.0)
        joined = torch.cat(layers, dim=-1).float()
        values = torch.cat((joined[:, :1], norm @ joined), dim=1)
        return (
            values.reshape(joined.size(0), 4, len(layers), old.D)
            .transpose(1, 2)
            .flatten(1)
        )


@torch.no_grad()
def observe(reader, field):
    """Same operation order, positional limit and tie rule as Deep."""
    if reader.training or len(reader.layers) != TAPS[-1] or reader.extra:
        raise ValueError("A frozen twelve-block reader is required")
    b, n = field.words.shape
    states = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        owner, visible, cells = reader.features(field)
        words = field.words.long()
        total = torch.zeros((b, n, old.LOCAL), device=words.device, dtype=torch.float32)
        total.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
        pos = torch.arange(n, device=cells.device).clamp_max(511)
        x = reader.start(reader.book(words) + reader.sequence[pos] + reader.fuse(total))
        x = reader.dropout(x)
        keep = (words != 1)[:, None, None, :]
        for i, layer in enumerate(reader.layers, 1):
            x = layer(x, keep)
            if i in TAPS:
                states.append(x)
        raw = reader.pick(field, x, cells, owner, visible)
    address = raw.argmax(1, keepdim=True)
    log_mass = raw.gather(1, address) - raw.logsumexp(1, keepdim=True)
    focus, query = old.regions(field, owner, address)
    count = torch.zeros_like(query).scatter_add_(1, owner, visible.float())
    weight = torch.stack((query, focus, count - query - focus), dim=1)
    return address[:, 0], torch.cat([pools(states, weight), log_mass.float()], dim=-1)


class Probe(nn.Module):
    """Same projection for each of the twelve groups of visual states."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(old.D), nn.Linear(old.D, 112), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(PARTS * 112 + 1, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.18),
            nn.Linear(256, 5),
        )

    def forward(self, x):
        if x.ndim != 2 or x.size(-1) != VECTOR:
            raise ValueError("Incomplete hidden evidence")
        layers = self.shared(x[:, :-1].reshape(len(x), PARTS, old.D)).flatten(1)
        return self.head(torch.cat((layers, x[:, -1:]), 1))


def objective(logits, status, language, coupling):
    """Place 128 singleton rows first, followed by 64 hits and 64 absent cases."""
    if logits.shape != (256, 5) or status.shape != (128,) or language.shape != (128,):
        raise ValueError("An incomplete training batch")
    out = logits.float()
    single = F.cross_entropy(out[:128, :3], status)
    script = F.cross_entropy(out[:128, 3:], language)
    pos, neg = (out[128:, 0] - out[128:, 2]).chunk(2)
    conditional = F.softplus(neg - pos).mean()
    return single + 0.1 * script + coupling * conditional, torch.stack(
        (single, script, conditional)
    ).detach()


def threshold(value, status):
    """Maximize balanced utility among tie-preserving upper sets.

    Scores are exact rationals with common denominator 2 * positives * absent.
    Reject below 65% retention. Scores tied at the cutoff are always released.
    """
    a = np.asarray(value, dtype=np.float64)
    y = np.asarray(status)
    if (
        a.shape != y.shape
        or a.ndim != 1
        or not np.isfinite(a).all()
        or not np.isin(y, [0, 1, 2]).all()
        or not (y == 0).any()
        or not (y == 2).any()
    ):
        raise ValueError("Missing or invalid calibration class")
    p = int((y != 2).sum())
    h = int((y == 0).sum())
    n = len(y) - p
    keep = []
    for cut in np.unique(a):
        wins = int(((a >= cut) & (y == 0)).sum())
        declines = int(((a < cut) & (y == 2)).sum())
        if wins * 20 >= 13 * h:
            keep.append((wins * n + declines * p, wins, float(cut), declines))
    merit, wins, cut, declines = max(keep)
    return dict(
        threshold=cut,
        hits=wins,
        declines=declines,
        available=h,
        positive=p,
        absent=n,
        utility=merit / (2 * p * n),
    )


def calibrate(values, outcome, lang):
    lang = np.asarray(lang)
    if lang.shape != np.shape(values) or not np.isin(lang, (0, 1)).all():
        raise ValueError("Invalid script labels")
    return [
        threshold(np.asarray(values)[lang == j], np.asarray(outcome)[lang == j])
        for j in (0, 1)
    ]


def score(v):
    if len(v) != 5 or not all(map(math.isfinite, v)):
        raise ValueError("Nonfinite reading")
    return int(v[4] > v[3]), float(v[0]) - float(v[2])


def release(values, cuts):
    language, value = score(values)
    cutoff = cuts[language]["threshold"]
    if not math.isfinite(cutoff):
        raise ValueError("Invalid calibration")
    return dict(language=language, value=value, cutoff=cutoff, accepted=value >= cutoff)


class Pass(Execution):
    """Reuse the optical grouping, the twelve blocks and existing graph buckets."""

    def __init__(self, model, heads, *, capture=False):
        if not heads or any(
            h.training or any(t.requires_grad for t in h.parameters())
            for h in heads.values()
        ):
            raise ValueError("Use fitted, frozen heads")
        self.heads = dict(heads)
        self.outputs = {}
        self.current = None
        self.latest = None
        super().__init__(model.reader, model.attention.lexicon, capture=capture)
        self.bytes += sum(t.numel() * t.element_size() for t in self.outputs.values())

    def _read(self, field):
        pick, x = observe(self.net, field)
        self.current = torch.cat([head(x) for head in self.heads.values()], dim=0)
        return torch.stack([pick.float(), x[:, -1].exp()], 1).flatten()

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.outputs[t, p] = self.current
        return replay

    @torch.inference_mode()
    def __call__(self, *inputs):
        self.latest = None
        result = super().__call__(*inputs)
        val = self.outputs[layout(*self.last_layout)] if self.buffers else self.current
        self.latest = dict(zip(self.heads, val.tolist(), strict=True))
        return result

    def take(self):
        result, self.latest = self.latest, None
        if result is None:
            raise RuntimeError("Missing observed score")
        return result


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def restore(path, digest, device):
    if sha(path) != digest:
        raise ValueError("Wrong decision weights")
    probe = Probe()
    probe.load_state_dict(load_file(str(path)), strict=True)
    return probe.to(device).eval().requires_grad_(False)


@dataclass(frozen=True)
class Decision:
    accepted: bool
    value: float
    cutoff: float
    language: int
    answer: object = None


class Reader:
    def __init__(self, model, head, cuts, *, capture=False):
        self.model = model
        self.cuts = cuts
        self.model.attention = Pass(model, dict(paired=head), capture=capture)

    @classmethod
    def load(cls, path=DEFAULT, *, sha256, device="cpu", capture=False):
        root = Path(path)
        if sha(root / NAME) != sha256:
            raise ValueError("Wrong visual reading distribution")
        book = json.loads((root / NAME).read_bytes())
        if book["reader"] != old.READER:
            raise ValueError("Wrong proposal model")
        system = old.System.load(old.DEEP, old.READER, device=device, capture=False)
        head = restore(root / "paired.safetensors", book["weights"]["paired"], device)
        return cls(system, head, book["cuts"]["paired"], capture=capture)

    @torch.inference_mode()
    def read(self, question, source):
        self.model.attention.latest = None
        proposal = self.model.read(question, source)
        values = self.model.attention.take()["paired"]
        decision = release(values, self.cuts)
        return Decision(**decision, answer=proposal if decision["accepted"] else None)
