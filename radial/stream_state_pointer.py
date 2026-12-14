"""Train a visual interval selector with the native model's intermediate states."""

from __future__ import annotations
import torch

from . import stream_image_pointer as visible
from . import stream_glyph_states as planes

ARMS = ("context", "symbol", "combined")
ABLATIONS = ("context", "symbol")


class Selector(visible.Pointer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Choose which observations to add")
        super().__init__("native")
        self.arm = arm
        self.has_context = arm != "symbol"
        self.has_symbol = arm != "context"
        self.width = planes.HEADS + self.has_context * planes.MID + self.has_symbol * planes.SIGNALS

    def observations(self, attention, lengths, *, omit=()):
        if any(k not in ABLATIONS for k in omit):
            raise ValueError("Choose a supported observation to suppress")
        rows, states, tokens = attention.split((planes.HEADS, planes.MID, planes.SIGNALS), -1)
        # Same first 160 columns as the frozen reference, even for partial windows.
        bias = lengths.float().log2()[:, None, None]
        c = ((bias - rows.float() / visible.DEPTH).clamp(-12, 10)) / 4
        mid = (
            (states.float() - 128) / 31
            if self.has_context and "context" not in omit
            else torch.zeros_like(states, dtype=c.dtype)
        )
        first = (
            (255.0 - tokens.float()) / 128
            if self.has_symbol and "symbol" not in omit
            else torch.zeros_like(tokens, dtype=c.dtype)
        )
        return torch.cat([c, mid, first], dim=-1)

    def forward(self, page, bank, *, suppress=False, omit=()):
        keys, aux, attention, sizes = page
        b, t = keys.shape
        if (
            not 2 <= t <= visible.CELLS
            or aux.shape != (b, t, visible.AUX)
            or sizes.shape != (b, 2)
            or attention is None
            or attention.shape != (b, t, planes.TOTAL)
        ):
            raise ValueError("Expected one state row per source position")
        n = sizes.sum(-1)
        valid = torch.arange(t, device=keys.device)[None, :] < n[:, None]
        x = self.ink(bank[keys].float() * self.scale) + self.form(aux.float() / 255.0)
        if not suppress:
            x = x + self.mass(self.observations(attention, n, omit=omit))
        for block in self.context:
            x = block(x, valid, self.rope[:, :t])
        first, last, q, k = self.edges(x).split([1, 1, visible.INTERACTION, visible.INTERACTION], -1)
        return visible.joint(first.squeeze(-1), last.squeeze(-1), q, k, self.length, sizes[:, 0], n)
