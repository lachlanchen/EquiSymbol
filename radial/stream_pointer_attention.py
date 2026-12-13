"""Move the last causal attention row back onto the observed characters.

A character can span tokens and a token can span characters. Each covered
byte gets its share of the token's mass. No spelling or state is needed on
the output side to recover an interval of the original page.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from .stream_codec import START, END, USER, ASSISTANT, PICTURE
from .stream_partner import OPEN, CLOSE, LIMIT
from .stream_language import rotate

WIDTHS = {"image": 0, "native": 160, "partner": 448}
MAX_WIDTH = max(WIDTHS.values())
DEPTH = 6.0
ASK = "\nQuote the shortest exact answer from the passage. Give only the quoted text."


@dataclass(frozen=True)
class View:
    ids: tuple[int, ...]
    # One entry per byte in the visually estimated question and passage.
    token: np.ndarray
    left: int
    right: int


def byte_owners(keys, words, text, start=0):
    if not text or not keys:
        raise ValueError("A nonempty reading is required")
    raw = [words[i] for i in keys]
    if b"".join(raw) != text.encode() or not all(raw):
        raise ValueError("Prompt changes a visual spelling")
    return np.repeat(np.arange(start, start + len(keys), dtype=np.int32), [len(x) for x in raw])


def frame(method, alphabet, question, page):
    """Each region is a separate reversible sequence. No token crosses a field."""
    q = tuple(alphabet.encode(question))
    p = tuple(alphabet.encode(page))
    if method == "native":
        start, sep, end = (START, PICTURE), (END, USER), (END, ASSISTANT)
    elif method == "partner":
        start = (OPEN, *alphabet.encode("user\n"))
        sep = tuple(alphabet.encode("\n"))
        end = (
            *alphabet.encode(ASK),
            CLOSE,
            *alphabet.encode("\n"),
            OPEN,
            *alphabet.encode("assistant\n"),
        )
    else:
        raise ValueError("Choose native or partner")
    ids = start + p + sep + q + end
    bp = byte_owners(p, alphabet.words, page, len(start))
    bq = byte_owners(q, alphabet.words, question, len(start) + len(p) + len(sep))
    return ids, np.concatenate((bq, bp))


def partition(method, alphabet, question, page, capacity=None):
    if not question or not page:
        raise ValueError("Supply both a question and a page")
    if capacity is None:
        capacity = 1024 if method == "native" else LIMIT
    work = [(0, len(page))]
    out = []
    while work:
        a, b = work.pop()
        ids, owners = frame(method, alphabet, question, page[a:b])
        if len(ids) <= capacity:
            out.append(View(ids, owners, a, b))
        elif b - a <= 1:
            raise ValueError("Question exceeds the context window")
        else:
            mid = (a + b) // 2
            work.extend(((mid, b), (a, mid)))
    return out


def alignment(text, owners):
    """Return source piece indices, inverse byte lengths and a byte mask."""
    raw = np.frombuffer(text.encode("utf8"), np.uint8)
    if len(owners) != len(raw) or len(raw) == 0:
        raise ValueError("Unaligned prompt")
    cuts = np.flatnonzero((raw & 192) != 128)
    ends = np.r_[cuts[1:], len(raw)]
    stride = cuts[:, None] + np.arange(4)
    valid = stride < ends[:, None]
    token = owners[np.minimum(stride, len(raw) - 1)]
    size = np.bincount(owners)[token]
    return token, np.where(valid, 1.0 / size, 0).astype(np.float32)


def packed(mass):
    return (mass.clamp_min(2.0 ** (-255 / DEPTH)).log2() * -DEPTH).round().clamp(0, 255).to(torch.uint8)


def transport(attention, terms, *, check=False):
    """Transport B,T,H softmaxes to one tensor for each variable length input."""
    batch, steps, h = attention.shape
    if len(terms) != batch:
        raise ValueError("Missing alignment")
    ii = []
    vv = []
    sizes = []
    for i, (text, addr) in enumerate(terms):
        if not 0 <= addr.min() <= addr.max() < steps:
            raise ValueError("Index outside the attention row")
        x, y = alignment(text, addr)
        ii.append(x + i * steps)
        vv.append(y)
        sizes.append(len(text))
    ids = torch.as_tensor(np.concatenate(ii), device=attention.device, dtype=torch.long)
    weights = torch.as_tensor(np.concatenate(vv), device=attention.device)
    a = attention.reshape(-1, h)
    out = (a.index_select(0, ids.flatten()).view(len(ids), 4, h) * weights[..., None]).sum(1)
    parts = out.split(sizes)
    if check:
        if not torch.isfinite(attention).all():
            raise ValueError("Unusable attention")
        for i, (_, addr) in enumerate(terms):
            seen = torch.as_tensor(np.unique(addr), dtype=torch.long, device=attention.device)
            torch.testing.assert_close(parts[i].sum(0), attention[i, seen].sum(0), rtol=2e-6, atol=2e-6)
    return parts


def last_row(q, k, last, scale):
    """Inputs after positional rotation, B,L,H,D with grouped keys."""
    b, length, h, d = q.shape
    kv = k.shape[2]
    selected = q[torch.arange(b, device=last.device), last].view(b, 1, kv, h // kv, d)
    score = (selected.float() * k.unsqueeze(3).float()).sum(-1).view(b, length, h) * scale
    padding = torch.arange(length, device=last.device)[None, :] > last[:, None]
    return score.masked_fill_(padding[..., None], -torch.inf).softmax(1)


def native_rows(net, ids, last):
    """Observe the actual qkv outputs once, including any weight sharing."""
    b, t = ids.shape
    rows = []

    def collect(projection, args, value):
        layer = net.layers[net.route[len(rows)]]
        assert projection is layer.qkv
        all_qkv = value.view(b, t, -1, layer.dim)
        q, k, _ = all_qkv.split([layer.heads, layer.kv, layer.kv], 2)
        cs = net.cs[:, :t].to(value.dtype)
        rows.append(last_row(rotate(q, cs), rotate(k, cs), last, layer.dim**-0.5))

    with ExitStack() as stack:
        for layer in net.layers:
            stack.callback(layer.qkv.register_forward_hook(collect).remove)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            net.states(ids)
    if len(rows) != net.cfg.depth:
        raise RuntimeError("Wrong number of attention rows")
    return torch.cat(rows, -1)


def partner_rows(net, ids, last):
    """Observe the actual Qwen query and key normalization outputs."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    rows = []

    def frequencies(module, args, value):
        nonlocal cs
        cs = value

    def query(module, args, value):
        nonlocal q
        q = value.transpose(1, 2)

    def key(module, args, value):
        nonlocal q
        a = net.layers[len(rows)].self_attn
        assert q is not None and a.k_norm is module and cs is not None
        r, s = apply_rotary_pos_emb(q, value.transpose(1, 2), *cs)
        rows.append(last_row(r.transpose(1, 2), s.transpose(1, 2), last, a.scaling))
        q = None

    q, cs = None, None
    with ExitStack() as stack:
        stack.callback(net.rotary_emb.register_forward_hook(frequencies).remove)
        for layer in net.layers:
            att = layer.self_attn
            stack.callback(att.q_norm.register_forward_hook(query).remove)
            stack.callback(att.k_norm.register_forward_hook(key).remove)
        net(input_ids=ids, use_cache=False)
    if len(rows) != len(net.layers) or q is not None:
        raise RuntimeError("Incomplete partner attention")
    return torch.cat(rows, -1)


def pack_batches(views, budget):
    if budget < 1:
        raise ValueError("Use a positive token budget")
    order = sorted(range(len(views)), key=lambda j: -len(views[j][1].ids))
    base = 0
    while base < len(order):
        n = len(views[order[base]][1].ids)
        ids = order[base : base + max(1, budget // n)]
        yield [views[i] for i in ids]
        base += len(ids)


@torch.inference_mode()
def evidence(method, alphabet, net, inputs, *, budget=6144, verify=False, notify=None):
    """Obtain the quantized observations for each (question, passage) pair.

    The caller holds the model's inference lock across this function.
    Padding is always to the right. A causal prefix cannot see it.
    """
    if net.training or method not in {"native", "partner"}:
        raise ValueError("Freeze the language model")
    device = next(net.parameters()).device
    measure = native_rows if method == "native" else partner_rows
    width = WIDTHS[method]
    work = []
    out = []
    count = []
    for index, (question, page) in enumerate(inputs):
        parts = partition(method, alphabet, question, page)
        count.append(len(parts))
        for block in parts:
            work.append((index, block))
        if notify is not None:
            notify(index, parts)
        out.append(
            None if len(parts) == 1 else torch.zeros((len(question) + len(page), width), device=device)
        )
    for group in pack_batches(work, budget):
        length = max(len(v.ids) for _, v in group)
        x = np.zeros((len(group), length), np.int64)
        last = []
        terms = []
        for j, (i, v) in enumerate(group):
            q, p = inputs[i]
            x[j, : len(v.ids)] = v.ids
            last.append(len(v.ids) - 1)
            terms.append((q + p[v.left : v.right], v.token))
        att = measure(net, torch.as_tensor(x, device=device), torch.tensor(last, device=device))
        if att.shape != (len(group), length, width):
            raise ValueError("Attention shape")
        if verify:
            torch.testing.assert_close(att.sum(1), torch.ones_like(att[:, 0]), rtol=2e-6, atol=2e-6)
        for (i, v), value in zip(group, transport(att, terms, check=verify), strict=True):
            n = len(inputs[i][0])
            if count[i] == 1:
                out[i] = packed(value)
            else:
                out[i][:n] += value[:n] / count[i]
                out[i][n + v.left : n + v.right] = value[n:] / count[i]
    return [v if n == 1 else packed(v) for v, n in zip(out, count, strict=True)]
