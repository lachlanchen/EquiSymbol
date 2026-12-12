"""A narrow contextual readout sharing the multilingual line convolution.

The only additional evidence at test time is the same original strip.
The proposal may abstain on any row. Column geometry and alphabet indexing
are the same for both readouts.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 384
HIDDEN = 56
REJECT = 96


def frozen_features(net, stripes):
    """Pool two bands at quarter scale and retain the complete final state."""
    if stripes.ndim != 4 or stripes.shape[1:3] != (1, 32):
        raise ValueError("Expected one channel of height 32")
    x = (stripes - .25) * 2
    for j, layer in enumerate(net.trunk):
        x = layer(x)
        if j == 7:
            middle = F.avg_pool2d(x, (2, 1)).flatten(1, 2)
    return torch.cat((x.squeeze(2), middle), 1).transpose(1, 2)


def printable(text):
    """Reserve 0 for CTC blank and 96 for the multilingual fallback."""
    return [ord(c) - 31 if ' ' <= c <= '~' else REJECT for c in text]


def minimum_frames(codes):
    return len(codes) + sum(a == b for a, b in zip(codes, codes[1:]))


class Stencil(nn.Module):
    def __init__(self):
        super().__init__()
        self.final_norm = nn.LayerNorm(192)
        self.detail_norm = nn.LayerNorm(192)
        self.context = nn.LSTM(WIDTH, HIDDEN, batch_first=True, bidirectional=True)
        self.post = nn.LayerNorm(HIDDEN * 2)
        self.classify = nn.Linear(192 + HIDDEN * 2, REJECT + 1)
        self.script = nn.Linear(192 + HIDDEN * 2, 1)
        self.dropout = nn.Dropout(.17)
        with torch.no_grad():
            self.classify.bias[0] = 2.3

    def forward(self, features, lengths):
        # Pad only the recurrent observations. Prefix masking of the output
        # alone would make the result depend on the other rows in the batch.
        z, detail = features.split(192, dim=-1)
        z = self.final_norm(z)
        x = self.dropout(torch.cat((z, self.detail_norm(detail)), -1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        h = self.context(packed)[0]
        h, _ = nn.utils.rnn.pad_packed_sequence(
            h, batch_first=True, total_length=features.shape[1])
        state = self.dropout(torch.cat((z, self.post(h)), -1))
        a = self.script(state).squeeze(-1)
        pad = torch.arange(a.shape[1],device=a.device)[None] >= lengths.to(a.device)[:,None]
        # Accumulate contrary evidence over all valid frames.
        support = -torch.logsumexp((-a).masked_fill(pad, -torch.inf), dim=1)
        return self.classify(state).log_softmax(-1), support

    def loss(self, features, steps, labels, lengths):
        lp, support = self(features, steps)
        cost = F.ctc_loss(lp.transpose(0, 1).contiguous(), labels, steps,
                          lengths, reduction='none')
        known = (labels != REJECT).all(1)
        weight = torch.where(known, 1., .35)
        return ((cost * weight).sum() / (lengths * weight).sum().clamp_min(1)
                + .16 * F.binary_cross_entropy_with_logits(support, known.float()))


def choose(candidate, script, incumbent, lengths):
    """Abstain if a visible multilingual recognition is confident."""
    scores, ids = candidate.max(2)
    base, mass = incumbent
    pad = torch.arange(ids.shape[1], device=ids.device)[None] >= lengths.to(ids.device)[:, None]
    outside = (base >= REJECT) & (mass > -.51)
    veto = ((outside | (ids == REJECT)) & ~pad).any(1)
    use = (script.sigmoid() >= .80) & ~veto
    return (torch.where(use[:, None], ids, base),
            torch.where(use[:, None], scores, mass), use)
