"""Language evidence aligned to original glyph addresses in one causal pass."""

from __future__ import annotations
from contextlib import ExitStack
import numpy as np
import torch
from torch.nn import functional as F

from . import stream_pointer_attention as attn
from .stream_first_symbol import SIGNALS, compiled

PLANES = (8, 16)
CHANNELS = 128
CHOSEN = tuple(int(x) for x in np.random.Generator(np.random.PCG64(125411)).permutation(640)[:CHANNELS])
MID = CHANNELS * len(PLANES)
HEADS = attn.WIDTHS["native"]
TOTAL = HEADS + MID + SIGNALS


def center(state, indices):
    if state.size(-1) != 640:
        raise ValueError("This projection requires the native width")
    z = state.float()
    z = z - z.mean(-1, keepdim=True)
    rms = z.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return z.index_select(-1, indices) / rms


@torch.inference_mode()
def forward(net, ids, last):
    """Observe the frozen residual outputs alongside the existing attention rows."""
    B, T = ids.shape
    steps = []
    states = []
    table = []
    normalized = []
    indices = torch.tensor(CHOSEN, device=ids.device)

    def collect(layer, args, output):
        i = len(steps)
        if layer is not net.layers[net.route[i]]:
            raise RuntimeError("Unexpected block order")
        steps.append(i + 1)
        if i + 1 in PLANES:
            states.append(center(output, indices))

    def end(layer, args, y):
        normalized.append(y[torch.arange(B, device=ids.device), last])

    def dictionary(layer, args, out):
        table.append(out)

    if net.training or len(net.route) != PLANES[-1]:
        raise ValueError("Attach the frozen 16-block native model")
    with ExitStack() as stack:
        for layer in net.layers:
            stack.callback(layer.register_forward_hook(collect).remove)
        stack.callback(net.out_norm.register_forward_hook(end).remove)
        stack.callback(net.dic.register_forward_hook(dictionary).remove)
        heads = attn.native_rows(net, ids, last)
    if (len(steps), len(states), len(table), len(normalized)) != (16, 2, 1, 1):
        raise RuntimeError("Incomplete language observations")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        logits = F.linear(normalized[0][:, None, :], table[0])
    return heads, torch.cat(states, -1), logits[:, 0].float().softmax(-1)


def align(states, terms):
    """Average scalars over a glyph's bytes. Token lengths do not weight a state."""
    batch, length, width = states.shape
    if len(terms) != batch:
        raise ValueError("Missing batch item")
    which = []
    weights = []
    for i, (text, source) in enumerate(terms):
        word, frac = attn.alignment(text, source)
        if word.min() < 0 or word.max() >= length:
            raise ValueError("Invalid state address")
        keep = frac != 0
        weights.append((keep / keep.sum(1, keepdims=True)).astype("f4"))
        which.append(word + i * length)
    index = torch.as_tensor(np.concatenate(which), device=states.device, dtype=torch.long)
    scale = torch.as_tensor(np.concatenate(weights), device=states.device)
    bank = states.view(-1, width)
    return (bank.index_select(0, index.flatten()).view(-1, 4, width) * scale[..., None]).sum(1)


def code(x):
    att, mid, p = x.split([HEADS, MID, SIGNALS], -1)
    signed = (mid.clamp(-4, 4) * 31).round().add_(128).to(torch.uint8)
    bits = (-8 * p.clamp_min(2**-32).log2()).round().clamp_(0, 255).to(torch.uint8)
    return torch.cat((attn.packed(att), signed, bits), -1)


@torch.inference_mode()
def evidence(alphabet, net, inputs, *, budget=6144, verify=False, capture=None, notify=None):
    """Return one byte matrix per pair. Caller holds the model inference lock."""
    device = next(net.parameters()).device
    vocabulary = compiled(tuple(alphabet.words))
    jobs, counts, outputs = [], [], []
    for i, (q, p) in enumerate(inputs):
        views = attn.partition("native", alphabet, q, p)
        jobs.extend((i, v) for v in views)
        counts.append(len(views))
        if notify is not None:
            notify(i, views)
        outputs.append(None if len(views) == 1 else torch.zeros(len(q) + len(p), TOTAL, device=device))
    for batch in attn.pack_batches(jobs, budget):
        steps = max(len(v.ids) for _, v in batch)
        ids = np.zeros((len(batch), steps), np.int64)
        last = []
        terms = []
        pairs = []
        for j, (i, v) in enumerate(batch):
            q, p = inputs[i]
            ids[j, : len(v.ids)] = v.ids
            last.append(len(v.ids) - 1)
            p = p[v.left : v.right]
            terms.append((q + p, v.token))
            pairs.append((q, p))
        heads, mid, dist = forward(
            net, torch.as_tensor(ids, device=device), torch.tensor(last, device=device)
        )
        symbols = torch.as_tensor(vocabulary.masses(pairs, dist.cpu().numpy()), device=device)
        values = torch.cat(
            (torch.cat(attn.transport(heads, terms, check=verify)), align(mid, terms), symbols), -1
        )
        if verify and not torch.isfinite(values).all():
            raise ValueError("Non-finite language observations")
        if capture is not None:
            capture(batch, pairs, dist, mid, values)
        for (i, v), matrix in zip(batch, values.split([len(t) for t, _ in terms]), strict=True):
            if counts[i] == 1:
                outputs[i] = code(matrix)
            else:
                n = len(inputs[i][0])
                outputs[i][:n] += matrix[:n] / counts[i]
                outputs[i][n + v.left : n + v.right] = matrix[n:]
                outputs[i][n + v.left : n + v.right, :HEADS] /= counts[i]
    return [z if n == 1 else code(z) for z, n in zip(outputs, counts, strict=True)]
