"""Teach the interval choice of a visual writer without choosing a spelling.

The target is a strip of observable ink. All occurrences in the same source
field are acceptable. The action gate and the ink feedback path stay frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from safetensors.torch import load, save
import torch
import torch.nn.functional as F

from radial import stream_written_page as native
from radial.stream_folio import Folio

from .scene import Scene


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def occurrences(sequence, strip):
    """Inclusive endpoints for each occurrence, including overlapping copies."""
    if len(strip) == 0:
        raise ValueError("Supply a nonempty strip")
    # KMP failure links do not require a glyph vocabulary, only equality.
    table = [0] * len(strip)
    j = 0
    for i in range(1, len(strip)):
        while j and strip[i] != strip[j]:
            j = table[j - 1]
        j += int(strip[i] == strip[j])
        table[i] = j
    j = 0
    for i, value in enumerate(sequence):
        while j and value != strip[j]:
            j = table[j - 1]
        j += int(value == strip[j])
        if j == len(strip):
            yield i + 1 - j, i
            j = table[j - 1]


def _anonymous(x):
    if isinstance(x, Scene):
        x = x.working.visual
    if not isinstance(x, Folio) or not len(x):
        raise ValueError("Use a nonempty Folio or prepared Scene")
    return x.strip_labels()


@dataclass(frozen=True)
class Quotation:
    """A question, a single source and the required answer exactly as pictured."""

    question: Folio | Scene
    source: Folio | Scene
    answer: Folio | Scene

    def compile(self):
        q, p, y = map(_anonymous, (self.question, self.source, self.answer))
        spans = tuple(occurrences(p.cells, y.cells))
        if not spans:
            raise ValueError("Target pixels do not occur in this source")
        page = native.Page.query(q, passage=p)
        start = page.roles.index(native.SOURCE) + 1
        return page, tuple((a + start, b + start) for a, b in spans)


@dataclass(frozen=True)
class Intervals:
    first: torch.Tensor
    last: torch.Tensor
    valid: torch.Tensor

    @classmethod
    def pack(cls, groups, device):
        """Pack nonempty sets of distinct inclusive (first,last) integer pairs."""
        groups = [tuple(tuple(p) for p in row) for row in groups]
        if not groups or not all(groups):
            raise ValueError("Use at least one interval per question")
        if any(len(set(row)) != len(row) for row in groups):
            raise ValueError("Duplicated address would count its probability twice")
        if any(
            not _integer(a) or not _integer(b) or not 0 <= a <= b < 4096
            for row in groups
            for a, b in row
        ):
            raise ValueError("Use ordered integer endpoints in a page of up to 4096 positions")
        n = max(map(len, groups))
        rows = [row + (row[0],) * (n - len(row)) for row in groups]
        t = torch.tensor(rows, dtype=torch.long, device=device)
        used = (
            torch.arange(n, device=device)[None, :]
            < torch.tensor([len(r) for r in groups], device=device)[:, None]
        )
        return cls(t[..., 0], t[..., 1], used)


def log_mass(writer, memory, h, intervals, *, block=8):
    """Log probability of a set of equal source intervals given LIFT.

    The end distribution depends on the start. Normalize over *all* legal
    positions before pooling. Do not normalize on a gold shortlist.
    """
    n = memory.cells.size(0)
    if h.ndim != 3 or h.shape[:2] != (n, 1) or not _integer(block) or block < 1:
        raise ValueError("Use one hidden state per source and a positive block size")
    u, v, valid = intervals.first, intervals.last, intervals.valid
    if u.ndim != 2 or u.shape[0] != n or u.shape != v.shape or u.shape != valid.shape or not u.size(1):
        raise ValueError("Expected a packed set of addresses for each row")
    if valid.dtype != torch.bool or u.dtype != torch.long or v.dtype != torch.long:
        raise ValueError("Expected integer addresses and Boolean membership")
    if u.size(1) > 1:
        ids = (u * 4096 + v).masked_fill(~valid, -1).sort(dim=1).values
        torch._assert_async(
            ((ids[:, 1:] < 0) | (ids[:, 1:] != ids[:, :-1])).all(), "Duplicate target interval"
        )
    # Indices outside the page would fail gather. The clamped indices are
    # used only in the guard, never to stand in for the target.
    safe = u.clamp(0, memory.cells.size(1) - 1)
    allowed = (u == safe) & (v >= u) & memory.cells.gather(1, safe) & (v <= memory.last.gather(1, safe))
    torch._assert_async(
        (allowed | ~valid).all() & valid.any(1).all(),
        "Interval crosses a role or ends outside its field",
    )
    u = u.masked_fill(~valid, 0)
    v = v.masked_fill(~valid, 0)
    start = writer.starts(memory, h)[:, 0].float().log_softmax(-1).gather(1, u)
    parts = []
    for a, b in zip(u.split(block, 1), v.split(block, 1), strict=True):
        end = writer.stops(memory, h.expand(-1, a.size(1), -1), a)
        parts.append(F.log_softmax(end.float(), dim=-1).gather(2, b[..., None]).squeeze(2))
    route = start + torch.cat(parts, 1)
    return torch.logsumexp(route.masked_fill(~valid, -torch.inf), 1)


def address_parameters(model):
    return {
        k: p
        for k, p in model.named_parameters()
        if k.split(".", 1)[0] in ("slots", "start", "end", "length")
    }


def freeze(model):
    """Keep all ordinary decoding behaviour. Return just the parameters to tune."""
    model.requires_grad_(False)
    model.eval()
    params = address_parameters(model)
    if not params:
        raise ValueError("No visual address head")
    for p in params.values():
        p.requires_grad_(True)
    return params


def initial(model, pixels, roles):
    """Frozen memory and initial hidden state, before any action or answer."""
    with torch.no_grad():
        memory = model.encode(pixels, roles)
        n = len(roles)
        history = native.sampling.fresh(n, roles.device)
        h, _ = model.decode(memory, history)
    return memory, h


def score(model, memory, h, targets):
    keys = model.slots(memory.visible)
    start, end = keys.chunk(2, dim=-1)
    return log_mass(model, memory._replace(start=start, end=end), h, targets)


def _signature(parent):
    if (
        not isinstance(parent, str)
        or len(parent) != 64
        or any(c not in "0123456789abcdef" for c in parent)
    ):
        raise ValueError("Use the parent weight digest")
    return torch.tensor(list(bytes.fromhex(parent)), dtype=torch.uint8)


def export(model, parent):
    """Safe, additive package of replacement tensors bound to a base writer."""
    values = {k: p.detach().cpu().contiguous() for k, p in sorted(address_parameters(model).items())}
    if not values or any(not bool(torch.isfinite(p).all()) for p in values.values()):
        raise ValueError("Missing or nonfinite address weights")
    return save(dict(values, parent=_signature(parent)))


def restore(model, parent, data, expected):
    """Check the entire patch before modifying any tensor."""
    if not isinstance(data, bytes) or sha256(data).hexdigest() != expected:
        raise ValueError("Wrong address checkpoint")
    weights = load(data)
    root = weights.pop("parent", None)
    if root is None or root.dtype != torch.uint8 or not torch.equal(root, _signature(parent)):
        raise ValueError("Address weights belong to a different parent")
    params = address_parameters(model)
    if not params or weights.keys() != params.keys():
        raise ValueError("Unexpected address parameters")
    for name, p in params.items():
        other = weights[name]
        if other.shape != p.shape or other.dtype != p.dtype or not bool(torch.isfinite(other).all()):
            raise ValueError(f"Wrong tensor for {name}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])


def attach(writer, file, digest):
    """Attach verified address parameters to a freshly loaded checkpoint."""
    pen = writer.writer
    if getattr(pen, "address_digest", None) is not None:
        raise ValueError("Load a fresh writer before changing adapters")
    restore(pen.writer.model, pen.digest, Path(file).read_bytes(), digest)
    pen.address_digest = digest
    return writer


class Trainer:
    """Optimize the first visual quotation given the LIFT action.

    Use a dedicated writer for training. Export the patch and load it into
    a clean writer for inference. All new gradients terminate at the four
    existing address modules.
    """

    def __init__(self, writer, *, rate=3e-4, decay=0.01):
        self.pen = writer.writer
        if getattr(self.pen, "address_digest", None) is not None:
            raise ValueError("Start from a clean checkpoint")
        self.net = self.pen.writer.model
        self.pen.address_digest = "training"
        self.params = freeze(self.net)
        self.optimizer = optimizer(self.params, rate, decay)

    def losses(self, examples):
        if not examples:
            raise ValueError("Supply at least one example")
        pages, targets = zip(*(x.compile() for x in examples), strict=True)
        device = self.pen.device
        view = native.observe(self.pen.writer.camera, pages, device)
        # Copy tensors created by the evaluation-only camera to ordinary form.
        batch = Intervals.pack(targets, device)
        return -score(self.net, *initial(self.net, view.pixels.clone(), view.roles.clone()), batch)

    def step(self, examples):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.losses(examples).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return float(loss.detach())

    def export(self):
        return export(self.net, self.pen.digest)


def optimizer(params, rate=3e-4, decay=0.01):
    groups = [
        dict(params=[p for p in params.values() if p.ndim >= 2], weight_decay=decay),
        dict(params=[p for p in params.values() if p.ndim < 2], weight_decay=0.0),
    ]
    return torch.optim.AdamW(groups, lr=rate, betas=(0.9, 0.95), eps=1e-8)
