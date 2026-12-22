"""One detached visual prefix, three separate parameter and optimizer states."""

from dataclasses import dataclass
import math

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.checkpoint import checkpoint

from equisymbol.visual_dialogue import reading_gain as gain, network as n, prompt
from equisymbol.visual_dialogue import question_contrast as objective
from research.visual_dialogue import learn
from . import study as s, engine as e


def rate(number, total):
    if not 1 <= number <= total:
        raise ValueError("Optimizer time")
    if number <= 32:
        return 0.001 * number / 32
    phase = (number - 32) / (total - 32)
    return 0.0001 + 0.00045 * (1 + math.cos(math.pi * phase))


def fresh(device):
    result = {}
    for name in s.FITS:
        delta = gain.Gain().to(device)
        if sum(u.numel() for u in delta.parameters()) != gain.COUNT:
            raise ArithmeticError("Wrong parameter count")
        op = torch.optim.AdamW(
            delta.parameters(),
            lr=0.001 / 32,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            fused=device.type == "cuda",
        )
        result[name] = (delta, op)
    return result


def identities(arms):
    return {name: learn.digest(delta.state_dict()) for name, (delta, _) in arms.items()}


def suffix(trunk, states, positions):
    """Recompute two layers locally in backward. No dropout or mutable cache."""
    lm = trunk.language_model
    clock = torch.arange(states.shape[1], device=states.device)
    rotary = lm.rotary_emb(states, positions[1:])
    start = n.cut_index(trunk, n.BLOCKS)
    if positions.shape != (4, *states.shape[:2]) or start != 26 or len(lm.layers) != 36:
        raise ValueError("Unexpected adaptation boundary")

    def block(x, i):
        for k in (i, i + 1):
            x = lm.layers[k](
                x,
                position_embeddings=rotary,
                position_ids=positions[0],
                attention_mask=None,
                use_cache=False,
                cache_position=clock,
            )
        return x

    for i in range(start, len(lm.layers), 2):
        states = checkpoint(
            block, states, i, use_reentrant=False, preserve_rng_state=False
        )
    return lm.norm(states)


@dataclass(frozen=True)
class Page:
    hidden: torch.Tensor
    positions: torch.Tensor
    lengths: tuple
    replies: tuple
    pair: objective.Fork | None


def reading(net, data, page, *, keep=False):
    asks = data.prompts([q["turn"] for q in page["examples"]])
    replies = tuple(tuple(q["target"]) for q in page["examples"])
    args, starts, _ = prompt.batch(
        net.model, asks, device=net.device, completion=replies
    )
    # Inspect all target positions. Never use the answer symbol to score itself.
    for row, (p, r, t) in enumerate(zip(starts, replies, asks, strict=True)):
        got = args["input_ids"][row, : p + len(r) - 1].tolist()
        assert got == list(t.ids) + list(r[:-1]) and p == len(t.ids)
    h = n.encode(net.model, args)
    assert not h.requires_grad and h.dtype == torch.bfloat16
    p = Page(
        h,
        args["position_ids"],
        tuple(starts),
        replies,
        objective.branches().pair(replies),
    )
    return (p, args) if keep else p


def scores(net, p, *, recompute=True):
    terms = suffix if recompute else n.complete
    states = terms(net.model, p.hidden, p.positions)
    top = objective.select(states, p.lengths, p.replies)
    return net.lm_head(top)


def baseline_diagnostics(logits, p):
    # Both alternatives on the same Answer states, before this update.
    # The loss term is never added to the Answer gradients.
    if p.pair is None:
        return logits.new_zeros(7, dtype=torch.float64)
    t = p.pair.time
    rows = logits.detach()[[t, len(p.replies[0]) + t]].double()
    a = objective.margin(rows, p.pair.index(p.replies))
    b = objective.margin(rows, p.pair)
    idx, paint = torch.sigmoid(-a).square(), torch.sigmoid(-b).square()
    return torch.stack(
        (
            a.new_tensor(1.0),
            (idx != paint).double(),
            ((idx - paint).abs() > 1e-7).double(),
            ((a * b) < 0).double(),
            idx,
            paint,
            (idx - paint).abs(),
        )
    )


def descent(net, delta, arm, p, num):
    with delta.apply_to(net.model):
        values = scores(net, p)
        amount, summary = objective.credit(values, p.replies, p.pair, arm)
        compare = baseline_diagnostics(values, p) if arm == "answer" else None
        (amount / num).backward()
    return summary, compare


def step(net, data, arms, lessons, number, total):
    result = e.counts(lessons)
    n_questions = result["questions"]
    for _, op in arms.values():
        op.zero_grad(set_to_none=True)
    summary = torch.zeros((3, 2), device=net.device, dtype=torch.float64)
    check = summary.new_zeros(7)
    slots = 0
    for page in lessons:
        p = reading(net, data, page)
        slots += p.hidden.shape[0] * p.hidden.shape[1]
        for i, arm in enumerate(s.FITS):
            val, diag = descent(net, arms[arm][0], arm, p, n_questions)
            summary[i] += val
            if diag is not None:
                check += diag
        del p

    norms = []
    lr = rate(number, total)
    for delta, op in arms.values():
        op.param_groups[0]["lr"] = lr
        norms.append(clip_grad_norm_(delta.parameters(), 1.0, error_if_nonfinite=True))
        op.step()
    track = torch.cat((summary.flatten(), torch.stack(norms).double(), check)).tolist()
    if not all(math.isfinite(x) for x in track):
        raise ArithmeticError("Nonfinite comparison")
    clock = dict(
        zip(
            (
                "pairs",
                "distinct",
                "different",
                "reversed",
                "index",
                "paint",
                "absolute",
            ),
            track[9:],
            strict=True,
        )
    )
    fits = {
        k: dict(
            ce=track[2 * i] / n_questions,
            aux=track[2 * i + 1] / n_questions,
            norm=track[6 + i],
        )
        for i, k in enumerate(s.FITS)
    }
    if fits["answer"]["aux"] != 0 or not all(
        0 <= v["aux"] <= 1.000001 for v in fits.values()
    ):
        raise ArithmeticError("Unnormalised contrast")
    return result | dict(update=number, lr=lr, slots=slots, arms=fits, matched=clock)


def grad(delta):
    return torch.cat([v.grad.detach().clone() for v in delta.parameters()])


def derivative(net, delta, p, *, direct):
    delta.zero_grad(set_to_none=True)
    with delta.apply_to(net.model):
        z = scores(net, p, recompute=not direct)
        loss, _ = objective.credit(z, p.replies, p.pair, "paint")
        loss.backward()
    gradient = grad(delta)
    if not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
        raise ArithmeticError("Invalid adjoint")
    return z.detach(), gradient


def verify_grad(net, page):
    delta = gain.Gain().to(net.device)
    a, da = derivative(net, delta, page, direct=True)
    b, db = derivative(net, delta, page, direct=False)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(da, db, rtol=1e-5, atol=1e-7)
    assert len(da) == gain.COUNT
    return dict(
        checked=len(da),
        different=int((da != db).sum()),
        max_gradient=float((da - db).abs().max()),
        positions=len(a),
        exact_logits=True,
    )


def totals(rows):
    total = {
        k: sum(v[k] for v in rows)
        for k in ("pages", "questions", "labels", "passed", "slots")
    }
    total["diagnostic"] = {
        k: sum(r["matched"][k] for r in rows) for k in rows[0]["matched"]
    }
    total["arms"] = {
        name: {
            metric: sum(r["arms"][name][metric] * r["questions"] for r in rows)
            / total["questions"]
            for metric in ("ce", "aux")
        }
        for name in s.FITS
    }
    return total
