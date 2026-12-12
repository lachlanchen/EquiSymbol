"""Upper bounds from visual evidence and the first language piece.

The next position scores are shared by every candidate. All unseen terms
are log probabilities with nonnegative coefficients. A mode is certified
only if its score strictly beats every omitted upper bound.
"""

from dataclasses import dataclass
import math
import torch

from .stream_contextual import Context, Factors, LEFT, RIGHT, VISION, ranking

CAPACITY = 64
COEFFICIENTS = (0.75, 0.5)


def fill(han, visual, initial, first, mandatory, count=CAPACITY):
    if len(set(han)) != len(han) or not set(mandatory).issubset(han):
        raise ValueError("Invalid inventory")
    bound = visual[han].double() + COEFFICIENTS[0] * initial.float().log_softmax(0)[first].double().cpu()
    if len(bound) != len(han) or not torch.isfinite(bound).all():
        raise ValueError("Invalid scores")
    keep = dict.fromkeys(mandatory)
    if not len(keep) <= count < len(han):
        raise ValueError("Expected some omitted labels")
    order = ranking(bound, len(han))
    for z in order:
        i = han[z]
        if i in keep:
            continue
        if len(keep) == count:
            return tuple(keep), float(bound[z])
        keep[i] = None
    raise ArithmeticError("missing omitted bound")


@dataclass(frozen=True)
class BoundedFactors(Factors):
    outside: float

    def certificate(self):
        if not math.isfinite(self.outside):
            raise ValueError("Invalid upper bound")
        best = max(
            v + COEFFICIENTS[0] * left + COEFFICIENTS[1] * right
            for v, left, right in zip(self.vision, self.given_left, self.given_right, strict=True)
        )
        return dict(best=best, omitted=self.outside, strict=best > self.outside)


class BoundedContext(Context):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.heads = [self.tokens[i][0] for i in self.han]

    @torch.inference_mode()
    def factors(self, pic, left, right):
        if len(left) > LEFT or len(right) > RIGHT:
            raise ValueError("Use a local window")
        vis = self.evidence(pic)
        best = [self.han[i] for i in ranking(vis[self.han], VISION)]
        prefix, history, initial, lexical = self._prefix(left)
        ids, outside = fill(self.han, vis, initial, self.heads, best + lexical)
        signs = tuple(self.letters[i] for i in ids)
        targets = [self.tokens[i] for i in ids]
        tail = self.words.encode(right)
        for c, word in zip(signs, targets, strict=True):
            if tuple(self.words.encode(left + c + right)) != (*prefix[1:], *word, *tail):
                raise ValueError("Unexpected word boundary")
        first, rest = self._terms(history, initial, targets, tail)
        return BoundedFactors(
            signs, tuple(float(vis[i]) for i in ids), first, rest, self.letters[lexical[0]], outside
        )

    def _terms(self, history, initial, targets, tail):
        lines = [(*word, *tail) for word in targets]
        width = max(map(len, lines))
        ids = torch.tensor([t + (0,) * (width - len(t)) for t in lines], device=self.device)
        first = initial.float().log_softmax(0)[ids[:, 0], None]
        if width > 1:
            states = continuations(self.language, history, self.keys, ids[:, :-1])
            logits = torch.nn.functional.linear(states, self.keys)
            gathered = logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None])
            parts = torch.cat([first, gathered.squeeze(-1)], dim=1).cpu().double()
        else:
            parts = first.cpu().double()
        heads = tuple(float(row[: len(w)].sum()) for row, w in zip(parts, targets, strict=True))
        rest = tuple(
            float(row[len(w) : len(w) + len(tail)].sum()) for row, w in zip(parts, targets, strict=True)
        )
        if any(v > 0 or not math.isfinite(v) for v in (*heads, *rest)):
            raise ArithmeticError("Unexpected log probability")
        return heads, rest


def continuations(net, cache, keys, ids):
    """Read a rectangular block against one immutable prefix.

    Every row has an independent continuation. Explicit offset masking
    lets every suffix position see all prefix positions and no future ones.
    """
    from .stream_language import rotate
    from torch.nn import functional as F

    if net.training or not cache or len(cache) != len(net.route) or ids.ndim != 2:
        raise ValueError("Expected a full inference cache and a matrix")
    n, t = ids.shape
    start = cache[0][0].shape[2]
    if start + t > net.cfg.context or not n or not t or cache[0][0].size(0) != 1:
        raise ValueError("Invalid continuation size")
    mask = torch.ones((t, start + t), dtype=torch.bool, device=ids.device).tril(diagonal=start)
    h = F.embedding(ids, keys)
    for k, j in enumerate(net.route):
        layer = net.layers[j]
        qkv = layer.qkv(layer.attention_norm(h)).view(n, t, -1, layer.dim)
        q, cur_k, cur_v = qkv.split([layer.heads, layer.kv, layer.kv], 2)
        cs = net.cs[:, start : start + t].to(qkv.dtype)
        prev_k, prev_v = cache[k]
        ka = torch.cat([prev_k.expand(n, -1, -1, -1), rotate(cur_k, cs).transpose(1, 2)], dim=2)
        va = torch.cat([prev_v.expand(n, -1, -1, -1), cur_v.transpose(1, 2)], dim=2)
        att = F.scaled_dot_product_attention(
            rotate(q, cs).transpose(1, 2), ka, va, attn_mask=mask, enable_gqa=layer.kv != layer.heads
        )
        h = h + layer.output(att.transpose(1, 2).reshape(n, t, -1))
        gate, value = layer.gate_and_value(layer.ff_norm(h)).chunk(2, -1)
        h = h + layer.down(F.silu(gate) * value)
    return net.out_norm(h)
