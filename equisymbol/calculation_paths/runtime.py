"""Project the question once, then continue in the same visual alphabet."""

import numpy as np
import torch

from equisymbol.phrase_ink import write
from equisymbol.phrase_ink.alphabet import MAX_MARKS
from .choice import SLOTS, choose

TEMP = 0.7
SEED = 30270601
TOP = 32


def uniforms(ordinal):
    # One independent PCG stream per sampled path. Path zero is always greedy.
    return np.stack(
        [np.zeros(MAX_MARKS, dtype=np.float64)]
        + [
            np.random.Generator(np.random.PCG64([SEED, ordinal, j])).random(MAX_MARKS)
            for j in range(1, SLOTS)
        ]
    )


def fork(state, copies):
    """Each sibling reads the exact cache and padding mask of its own prompt."""
    positions, valid, cache = state

    def tile(x):
        return x.repeat_interleave(copies, dim=0)

    return tile(positions), tile(valid), [(tile(k), tile(v)) for k, v in cache]


def select(logits, remaining, lengths, random, width):
    # As in greedy decoding, all legal visible runs including EOS compete.
    scores = logits.float()
    if np.min(remaining) < width:
        room = torch.as_tensor(remaining, device=scores.device)
        scores = scores.masked_fill(lengths[None, :] > room[:, None], -torch.inf)
    values, ids = torch.topk(scores, TOP, dim=1, sorted=True)
    peak, top = scores.max(dim=1)
    prob = torch.exp(peak - torch.logsumexp(scores, dim=1))
    # Keep the top-k set chosen by the accelerator, including any boundary ties.
    weights = torch.softmax(values.double() / TEMP, dim=1)
    u = torch.as_tensor(random, device=scores.device, dtype=torch.float64)
    cumulative = weights.cumsum(dim=1)
    index = (cumulative <= u[:, None]).sum(dim=1).clamp(max=TOP - 1)
    selected = ids.gather(1, index[:, None]).flatten()
    actual = weights.gather(1, index[:, None]).flatten()
    selected[::SLOTS] = top[::SLOTS]
    actual[::SLOTS] = prob[::SLOTS]
    rows = (
        torch.stack([selected.double(), top.double(), actual, prob.double()], dim=1)
        .cpu()
        .numpy()
    )
    if not np.isfinite(rows).all() or np.any(rows[:, 2:] <= 0):
        raise FloatingPointError("Invalid continuation")
    return rows


@torch.inference_mode()
def write_many(net, tape, branches, problems, ordinals):
    if (
        not problems
        or len(problems) != len(ordinals)
        or len(set(ordinals)) != len(ordinals)
    ):
        raise ValueError("Expected distinct requested problems")
    if not all(p.within for p in problems) or branches.paths is not tape.abc.paths:
        raise ValueError("Question is outside the visual writer")
    logits, state = write.begin(net, [p.line for p in problems])
    logits = logits.repeat_interleave(SLOTS, dim=0)
    state = fork(state, SLOTS)
    n = len(problems) * SLOTS
    random = np.concatenate([uniforms(i) for i in ordinals], axis=0)
    lengths = torch.as_tensor(branches.lengths, device=logits.device)
    remains = np.full(n, MAX_MARKS, dtype=np.int32)
    closed = np.zeros(n, dtype=bool)
    traces = [[] for _ in range(n)]
    marks = [[] for _ in range(n)]
    abc, surface = tape.abc, tape.ink
    for step in range(MAX_MARKS):
        choices = select(logits, remains, lengths, random[:, step], branches.maximum)
        feed = [0] * n
        for i in range(n):
            if closed[i]:
                continue
            item, peak, p, prob = choices[i]
            key = int(item)
            traces[i].append((key, int(peak), float(p), float(prob), key))
            if key:
                feedback, cell = abc.feedback(surface, key)
                assert feedback == key and 0 < len(cell) <= remains[i]
                feed[i] = feedback
                marks[i].extend(cell)
                remains[i] -= len(cell)
            closed[i] = not key or remains[i] == 0
        if closed.all():
            break
        logits, state = write.after(net, state, feed)
    assert closed.all()
    out = []
    for j in range(0, n, SLOTS):
        paths = [
            write.output(surface, abc, marks[k], traces[k], "run")
            for k in range(j, j + SLOTS)
        ]
        out.append((paths, choose(paths)))
    return out
