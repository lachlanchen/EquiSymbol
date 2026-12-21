"""Shared runtime for restoring two registered readers on identical physical fields."""

from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from equisymbol.visual_dialogue import gap_decision as g, idiom_paths as p
from . import study as s

BATCH = 64
READERS = ("meaning", "permutation")
DECODERS = ("independent", "distinct")


def restore(device):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    eye = g.Context(g.Palette.open(s.WEIGHTS / "atlas.npz"), device)
    for name in READERS:
        eye.add(name, s.train.weights(name), s.permutation(name))
    return eye


def layouts(data, f, n=None):
    sizes = data["sizes"][:n]
    x = data["x"][f, : int(sizes.sum())]
    y = data["y"][f, :n]
    group_ids = np.repeat(np.arange(len(sizes)), sizes)
    iso = np.full((len(y), 64), s.V, dtype=x.dtype)
    iso[:, 30:34] = 0
    if x[:, 30:34].any():
        raise ValueError("Query must be open")
    return np.vstack((x, iso)).astype(np.int64), np.vstack((y[group_ids], y)).astype(
        np.int64
    )


def parts(sizes):
    i = 0
    for group, count in enumerate(sizes):
        if not 1 <= count <= 10:
            raise ValueError("Publisher groups contain one to ten questions")
        yield group, slice(i, i + int(count))
        i += int(count)


def relations(terms, sizes):
    # Avoid independent Python scoring on ~56k small tensors. The only
    # cross-row policy is a rotation inside each original publisher group.
    n = int(sum(sizes))
    if terms.shape != (n + len(sizes), 10, 4, 4) or not np.isfinite(terms).all():
        raise ValueError("Expected both sets of complete fields")
    p_terms = torch.from_numpy(terms)
    ix = np.arange(n) + 1
    ends = np.cumsum(sizes)
    ix[ends - 1] = ends - sizes
    isolated = np.repeat(np.arange(len(sizes)), sizes)
    scores = p.policies(p_terms[:n], p_terms[n:][isolated])
    scores[:, :, -1] = scores[ix, :, 0]
    return scores.numpy()


def choose(scores, sizes):
    n = int(sum(sizes))
    if scores.shape != (n, 10, len(p.POLICIES)) or not np.isfinite(scores).all():
        raise ValueError("Invalid policies")
    direct = scores.argmax(axis=1).astype(np.uint8)
    distinct = np.full_like(direct, 255)
    for _, sl in parts(sizes):
        for j in range(scores.shape[-1]):
            i, k = linear_sum_assignment(scores[sl, :, j], maximize=True)
            distinct[sl, j][i] = k
    if (distinct > 9).any():
        raise ValueError("Missing responses")
    return np.stack((direct, distinct), axis=-1)


def choices(answers, data, face):
    table = data["address_" + face]
    ix = np.repeat(np.arange(len(table)), data["sizes"])
    return table[ix[:, None, None], answers]


def complexity(shape, gaps, groups):
    d = shape.width
    v = shape.classes
    w = shape.steps
    blocks = shape.blocks
    attention = (w + 1) * d
    stack = 2 * w * blocks * (4 * d * d + 3 * shape.hidden * d + attention)
    head = 2 * d * d
    full = d * v
    # MAC counts for one context, including all ten candidates. Direct
    # traversal reads two paths only. Factored also scores Open and Filled.
    k = 10
    n = 4
    slow = 2 * n * k * (stack + head + full)
    paths = (k + 1) * stack + 2 * n * k * (head + d)
    all_policies = paths + n * (k + 1) * (head + full)
    return dict(
        gaps=gaps,
        isolated_fields=groups,
        directional_pair_mac=stack,
        conditional_head_mac=head,
        all_logits_mac=full,
        two_paths_literal_mac=slow,
        two_paths_factored_mac=paths,
        with_open_filled_mac=all_policies,
        literal_total_mac=(gaps + groups) * slow,
        factored_total_mac=(gaps + groups) * all_policies,
        mac_ratio=slow / all_policies,
    )
