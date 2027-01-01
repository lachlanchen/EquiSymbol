"""A whole-path certificate for a greedy record interpolated toward the generator.

The endpoint scores are the actual computed binary32 values. No derivative
or model run at a counterfactual history is needed to find the first exit.
"""

import torch

CHECKS = (0.25, 0.5, 0.75, 1.0)


def summary(full, generator, ids, gate, contributions):
    x = ids - 1
    f, g = full.double(), generator.double()
    fx, gx = f.gather(-1, x), g.gather(-1, x)
    d = fx - f
    e = g - gx
    competitor = torch.where(e > 0, d / (d + e), 1.0)
    limit, y = competitor.min(-1, keepdim=True)
    rival = torch.where(limit < 1, y, x)
    fy = f.gather(-1, rival)
    gy = g.gather(-1, rival)
    top = g.argmax(-1, keepdim=True)
    crossings = [((1 - t) * f + t * g).argmax(-1, keepdim=True) != x for t in CHECKS]
    ties = d.eq(0).sum(-1, keepdim=True)
    return torch.cat(
        (
            x + 1,
            rival + 1,
            fx,
            fy,
            gx,
            gy,
            limit,
            gate,
            top + 1,
            contributions,
            ties,
            *crossings,
        ),
        -1,
    )


class Record:
    def __init__(self):
        self.rows = []

    def __call__(self, step, page, result, winner, running, plain, joined):
        assert len(self.rows) == step
        # Use the two endpoint laws of this exact decision.
        gate = result.mix.float().sigmoid() * page.keys.present[:, None]
        hit = (page.keys.addresses == winner).sum(-1, keepdim=True)
        self.rows.append(summary(joined[:, 0], plain[:, 0], winner, gate, hit))

    def read(self, replies):
        rows = torch.stack(self.rows, 1).cpu().tolist()
        for chain, item in zip(rows, replies, strict=True):
            ids = list(item.actions) + [1] * (item.stop == "eos")
            assert [v[0] for v in chain[: len(ids)]] == ids
            yield chain[: len(ids)]


def check(chain, answer, ablation):
    # Inspect the winning witness without float32 division and test invariance
    # at the endpoint, including a boundary where only the tie order matters.
    seq = answer["actions"] + [1] * (answer["stop"] == "eos")
    other = ablation["actions"] + [1] * (ablation["stop"] == "eos")
    assert len(seq) == len(chain) > 0
    minimum = 1.0
    point = None
    action = None
    ties = 0
    for i, vals in enumerate(chain):
        x, y, fx, fy, gx, gy, bound, gate, base, hits, n, *tests = vals
        assert (
            x == seq[i]
            and fx >= fy
            and n >= 1
            and 0 <= gate <= 1
            and 0 <= fx <= 1.00001
        )
        ties += int(n > 1)
        assert x != 1 or hits == 0
        if y == x:
            assert bound == 1 and fy == fx and gy == gx
        else:
            diff = fx - fy
            assert (
                gy > gx
                and 0 <= bound < 1
                and abs(bound - diff / (diff + (gy - gx))) < 1e-13
            )
            if bound < minimum:
                minimum, point = bound, i
        for t, switched in zip(CHECKS, tests, strict=True):
            if abs(t - bound) > 1e-12:
                assert bool(switched) == (t > bound)
        assert bool(tests[-1]) == (x != base)
        if action is None and x != base:
            action = i
    actual = next((i for i, (p, q) in enumerate(zip(seq, other)) if p != q), None)
    assert actual == action and (seq == other) == (actual is None)
    if action is not None:
        assert other[action] == chain[action][8]
    assert minimum == 1 or action is not None
    return dict(
        radius=minimum,
        witness=point,
        first_change=actual,
        ties=ties,
        changed=actual is not None,
        actions=len(chain),
        gate_sum=sum(x[7] for x in chain),
        copied=sum(x[9] > 0 for x in chain),
        repeat=sum(x[9] > 1 for x in chain),
        departure=[any(bool(x[11 + j]) for x in chain) for j in range(len(CHECKS))],
    )
