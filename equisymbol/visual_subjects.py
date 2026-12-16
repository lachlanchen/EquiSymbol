"""Select a subject directly from projected glyphs with one repeated visual block.

A selection is always an interval in the caller's original pictures. The
collection, if present, receives that strip only after selection.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from safetensors.torch import load
import torch
from torch import nn
import torch.nn.functional as F

from .learned_query import D, geometry, width, INTERVAL, optical, Folio, Span

DIM = 24
HEADS = 3
KEY = 8
DILATIONS = (1, 2, 4, 8, 16)
COUNT = 8688


def shifts(value, taps, d):
    # The same kernel acts repeatedly on wider intervals. No circular wrap.
    n = value.size(1)
    padded = F.pad(value, (0, 0, 2 * d, 2 * d))
    return sum(padded[:, j * d : j * d + n] * t for j, t in enumerate(taps.unbind(0)))


class SubjectLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Linear(D + 8, DIM)
        self.pre = nn.LayerNorm(DIM)
        self.offset = nn.Parameter(torch.empty(5, DIM))
        nn.init.uniform_(self.offset, -0.35, 0.35)
        self.mix = nn.Linear(DIM, DIM, bias=False)
        self.view = nn.Linear(DIM, 3 * DIM, bias=False)
        self.join = nn.Linear(DIM, DIM, bias=False)
        self.norm = nn.LayerNorm(DIM)
        self.gate = nn.Linear(DIM, 2 * DIM, bias=False)
        self.restore = nn.Linear(DIM, DIM, bias=False)
        self.end = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2 * KEY + 2, bias=False))
        self.length = nn.Parameter(-0.5 * torch.arange(1, INTERVAL + 1).float().log())
        if sum(x.numel() for x in self.parameters()) != COUNT:
            raise ArithmeticError("Changed boundary model")

    def forward(self, strip, layout, sizes):
        """Return scores in the same band as the single-query comparison.

        A row is reserved at the start for compatibility. It is never legal.
        """
        b, n, d = strip.shape
        if d != D or sizes.shape != (b,) or layout.shape[:2] != (b, n + 1) or layout.size(2) < 8:
            raise ValueError("Require the strip, its layout and a length per request")
        at = torch.arange(n, device=strip.device)
        use = at[None] < sizes[:, None]
        # Remove the reserved row, never access any cross-field features.
        seed = torch.cat((F.layer_norm(strip, (D,)), layout[:, 1:, :8]), -1)
        x = self.start(seed)
        for dilation in DILATIONS:
            h = self.pre(x).masked_fill(~use[..., None], 0)
            local = self.mix(shifts(h, self.offset.to(h.dtype), dilation))
            Q, K, V = (
                u.transpose(1, 2) for u in self.view(h).reshape(b, n, 3, HEADS, DIM // HEADS).unbind(2)
            )
            across = F.scaled_dot_product_attention(Q, K, V, attn_mask=use[:, None, None, :])
            x = x + 0.5 * (local + self.join(across.transpose(1, 2).reshape(b, n, DIM)))
            a, c = self.gate(self.norm(x)).chunk(2, -1)
            x = x + 0.5 * self.restore(F.silu(a) * c)
        a, c, left, right = self.end(x).split((1, 1, KEY, KEY), -1)
        pairs = torch.bmm(left, right.transpose(1, 2)).float() * (KEY**-0.5)
        pairs = pairs + a.float() + c.transpose(1, 2).float()
        offsets = torch.arange(INTERVAL, device=strip.device)
        right_at = at[:, None] + offsets[None]
        band = pairs.gather(-1, right_at.clamp_max(n - 1)[None].expand(b, n, INTERVAL))
        allowed = right_at[None] < sizes[:, None, None]
        y = (band + self.length).masked_fill(~allowed, -torch.inf)
        return F.pad(y.flatten(1), (INTERVAL, 0), value=-torch.inf)


def geometry_digest(reader):
    """Permit alternate readout heads only when their observed inputs match."""
    digest = sha256()
    for name, layer in (("eye", reader.eye), ("mapping", reader.layer.encoder.optical)):
        for k, z in sorted(layer.state_dict().items()):
            digest.update(repr((name, k, z.dtype, tuple(z.shape))).encode())
            digest.update(z.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.digest()


class Subject:
    def __init__(self, reader, head):
        self.reader = reader
        self.head = head

    @classmethod
    def load(cls, reader, path, digest):
        blob = Path(path).read_bytes()
        if sha256(blob).hexdigest() != digest or not digest:
            raise ValueError("Unexpected subject weights")
        state = load(blob)
        pin = state.pop("optics", None)
        if (
            pin is None
            or pin.shape != (32,)
            or pin.dtype != torch.uint8
            or bytes(pin.tolist()) != geometry_digest(reader)
        ):
            raise ValueError("Different optical reader")
        with torch.random.fork_rng(devices=[]):
            layer = SubjectLayer()
        expected = layer.state_dict()
        if set(expected) != set(state) or any(
            z.dtype != expected[k].dtype or z.shape != expected[k].shape or not torch.isfinite(z).all()
            for k, z in state.items()
        ):
            raise ValueError("Invalid subject layer")
        layer.load_state_dict(state, strict=True)
        layer = layer.to(reader.device).eval().requires_grad_(False)
        return cls(reader, layer)

    @torch.inference_mode()
    def select(self, question: Folio):
        if not isinstance(question, Folio):
            raise TypeError("Pass a rendered request")
        page = question.strip_labels()
        n = len(page)
        size = width(n)
        reader = self.reader
        device = reader.device
        cells = reader.layer.encoder.optical(optical(reader.eye, page.cells).to(device))
        strip = F.pad(cells, (0, 0, 0, size - 1 - n))[None]
        features = torch.from_numpy(geometry(n)).unsqueeze(0).to(device)
        scores = self.head(strip, features, torch.tensor([n], device=device))
        first = int(scores.argmax().item())
        a, r = divmod(first, INTERVAL)
        left, right = a - 1, a + r
        p1, p2 = scores.softmax(-1).topk(2).values[0].tolist()
        if not (0 <= left < right <= n and 0 <= p2 <= p1 <= 1):
            raise ArithmeticError("Invalid predicted address")
        return Span("question", left, right, page.take(range(left, right)), p1, p2)

    def visit(self, question, collection):
        from radial.ilm.library import Library

        return Library(self, collection, model=self.reader).visit(question)
