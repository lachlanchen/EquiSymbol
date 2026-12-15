"""Inspect all possible paintings at each recorded decision on the CPU.

Only the shared model uses a hierarchy. The tested optimization skips groups
strictly below the direct maximum. Compare its exact ties and pixel output
with exhaustive scoring, and repeat each law in float64.
"""

from __future__ import annotations

from collections import Counter
import math
from statistics import median
import sys
from time import perf_counter

import torch
from safetensors.torch import load_file

from radial import glyph_law as net
from research.glyph_law import reentry as old, emit, inputs as src
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

D = net.DIRECT
K = net.FAN
B = net.WIDTH
R = net.RANK


def exhaustive(pen, h):
    """Unnormalized log scores. Keep the exact same comparison as the fast path."""
    if isinstance(pen, net.Dense):
        return pen.rows(h)
    root = pen.root(h).float() + pen.bias
    groups = torch.arange(pen.groups)
    member = pen.inside(pen.project(h), groups).log_softmax(-1)
    tail = (root[0, D:, None] + member).reshape(-1)[: pen.total - D]
    return torch.cat([root[0, :D], tail])[None, :]


def active(pen, h):
    """Return all co-maximal retained indices and work counts for a single row."""
    if isinstance(pen, net.Dense):
        return exhaustive(pen, h), 0, pen.total, B * pen.total
    root = pen.root(h).float() + pen.bias
    retain = torch.where(root[0, D:] >= root[0, :D].max())[0]
    n = len(retain)
    scores = h.new_full((1, pen.total), -torch.inf)
    scores[:, :D] = root[:, :D]
    if n:
        tails = pen.inside(pen.project(h)[[0] * n], retain).log_softmax(-1)
        keys = D + retain[:, None] * K + torch.arange(K)
        mask = keys < pen.total
        scores[0, keys[mask]] = (root[0, D:][retain, None] + tails)[mask]
    rows = D + pen.groups + K * n
    macs = (D + pen.groups) * B + (B * R if n else 0) + n * R * K
    return scores, n, rows, macs


def analytic(pen, h):
    """Independent direct, hierarchical and flattened probability calculations."""
    a = h[0]
    if isinstance(pen, net.Dense):
        v = pen.rows.weight @ a
        return v, dict(normalization=float(abs(v.softmax(0).sum() - 1)))
    b = pen.root.weight @ a
    z = pen.project.weight @ a
    local = z * (1 + pen.gain) + pen.offset
    g = (local * local.sigmoid()) @ pen.members.weight.T
    lengths = (pen.total - D - K * torch.arange(len(g))).clamp(max=K)
    valid = torch.arange(K) < lengths[:, None]
    g = g.masked_fill(~valid, -torch.inf)
    root = torch.cat((b[:D], b[D:] + lengths.double().log()))
    log_c = g.log_softmax(-1)
    scores = torch.cat((b[:D], (root[D:, None] + log_c)[valid]))
    P = root.softmax(0)
    leaves = g.softmax(1) * P[D:, None]
    hierarchical = torch.cat((P[:D], leaves[valid]))
    # No learned bias or root normalizer is used to form the equivalent flat law.
    log_mean = torch.logsumexp(g, dim=1) - lengths.double().log()
    flat = torch.cat((b[:D], (b[D:, None] + g - log_mean[:, None])[valid]))
    centered = flat - flat.mean()
    keep = root[D:] >= root[:D].max()
    skip = ~keep
    bound = float((leaves.max(-1).values - P[D:]).max())
    safe = not bool(skip.any()) or bool((leaves[skip].max() < P[:D].max()))
    return scores, dict(
        normalization=float(abs(hierarchical.sum() - 1)),
        flatten_error=float((hierarchical - centered.softmax(0)).abs().max()),
        logit_difference=float((flat - scores).abs().max()),
        groups64=int(keep.sum()),
        largest_omitted=float(P[D:][skip].max()) if skip.any() else 0.0,
        direct=float(P[:D].max()),
        leaf_minus_parent=bound,
        strict=safe,
    )


def tied(scores):
    return torch.where(scores.flatten() == scores.max())[0].tolist()


def audit(pen, dp, h, picture, tag):
    # h is a single example, a deliberate guard against accidental batch effects.
    assert h.shape == (1, B) and h.dtype == torch.float32
    quick = pen.choose(h).item()
    fast, groups, rows, mac = active(pen, h)
    full = exhaustive(pen, h)
    ref = pen.log_distribution(h)
    wide, proof = analytic(dp, h.double())
    assert torch.isfinite(full).all() and torch.isfinite(wide).all()
    gap = wide.topk(2).values
    a, b, c, d = map(tied, (fast, full, ref, wide))
    finite = torch.isfinite(fast)
    restored = bool(torch.equal(pen.bank[quick], picture))
    return dict(
        draw=bool(tag[0]),
        step=int(tag[1]),
        chosen=quick,
        fast=a,
        full=b,
        normalized=c,
        double=d,
        same_ties=a == b,
        same_id=quick == b[0],
        same_ink=restored,
        same_normalized=quick == c[0],
        same_double=quick == d[0],
        exact_ties64=a == d,
        same_double_full=b[0] == d[0],
        read_rows=rows,
        groups=groups,
        linear_mac=mac,
        measured=proof,
        gap=float(gap[0] - gap[1]),
        rounding_delta=float((full - fast)[finite].abs().max()),
        max_error=float((full.double().reshape(-1) - wide).abs().max()),
    )


def summary(rows):
    n = len(rows)
    if not rows:
        return dict(n=0)
    hist = Counter(x["groups"] for x in rows)

    def avg(k):
        return sum(x[k] for x in rows) / n

    def peak(k):
        return max(x["measured"][k] for x in rows if k in x["measured"])

    proof = {
        k: peak(k)
        for k in (
            "normalization",
            "flatten_error",
            "leaf_minus_parent",
            "logit_difference",
            "largest_omitted",
        )
        if k in rows[0]["measured"]
    }
    counts = {
        k: sum(row[k] for row in rows)
        for k in (
            "same_ties",
            "same_id",
            "same_ink",
            "same_double",
            "same_normalized",
            "exact_ties64",
            "same_double_full",
        )
    }
    return dict(
        n=n,
        histogram=dict(sorted(hist.items())),
        average_groups=avg("groups"),
        average_rows=avg("read_rows"),
        average_mac=avg("linear_mac"),
        min_gap=min(x["gap"] for x in rows),
        max_binary32_error=max(x["max_error"] for x in rows),
        max_shape_difference=max(x["rounding_delta"] for x in rows),
        tied_single=sum(len(x["full"]) > 1 for x in rows),
        tied_double=sum(len(x["double"]) > 1 for x in rows),
        unsafe=sum(not x["measured"].get("strict", True) for x in rows),
        **counts,
        **proof,
    )


def classic(pen, h):
    return pen.bank.index_select(0, exhaustive(pen, h).argmax(-1)).float() / 255


def speed(pen, signals, expected, runs=5):
    calls = {"production": pen, "exhaustive": lambda h: classic(pen, h)}
    measured = []
    delays = {name: [] for name in calls}
    pack = [v.reshape(1, -1) for v in signals]
    for r in range(runs + 1):
        for key in list(calls) if r % 2 else list(reversed(calls)):
            fn = calls[key]
            t0 = perf_counter()
            answers = [fn(v) for v in pack]
            elapsed = perf_counter() - t0
            out = (torch.cat(answers) * 255).round().byte()
            del answers
            equal = int((out == expected).all(-1).sum())
            measured.append(dict(warm=r == 0, method=key, seconds=elapsed, hits=equal))
            if r:
                delays[key].append(elapsed)
    return dict(passes=measured, median={name: median(vals) for name, vals in delays.items()})


def uniform():
    """Roundoff in the size correction before any learned preferences."""
    cases = []
    for partial in (7, 97, 256):
        values = torch.zeros(147, K)
        values[-1, partial:] = -torch.inf
        base = torch.full((147,), K, dtype=torch.float32)
        base[-1] = partial
        terms = base.log()[:, None] + values.log_softmax(-1)
        tail = terms[torch.isfinite(terms)]
        flat = torch.cat((torch.zeros(D), tail))
        top = tied(flat)
        cases.append(
            dict(
                last_group=partial,
                n=len(flat),
                peak=float(flat.max()),
                minimum=float(flat.min()),
                ties=len(top),
                choice=top[0],
            )
        )
    return cases


def checked(arm, pin):
    report = old.PUBLIC / (arm + ".json")
    assert arm in old.CATEGORICAL and pin == sha(report)
    rec = read(report)
    assert rec["arm"] == arm and rec["procedure"] == old.RULE == sha(old.PUBLIC / "protocol.md")
    assert rec["search"] == sha(old.PUBLIC / "search.md") == old.SEARCH
    assert all(sha(file) == digest for file, digest in rec["code"].items())
    assert emit.validated(arm, rec["release"]) == rec["model"]
    file = old.LOCAL / arm / "inputs.safetensors"
    assert sha(file) == rec["inputs"]["file"]
    signals = load_file(str(file))
    tags = []
    for case in load_rows(old.LOCAL / arm / "replies.jsonl.gz", rec["ledger"]):
        trace = case["baseline"]["trace"]
        tags.extend((int(e["verb"] == old.native.pen.DRAW), i) for i, e in enumerate(trace))
    assert torch.equal(torch.tensor(tags, dtype=torch.int32), signals["decisions"])
    assert len(tags) == rec["inputs"]["n"] == len(signals["hidden"]) == len(signals["pictures"])
    assert sum(t[0] for t in tags) == rec["inputs"]["draws"]
    return rec, signals


@torch.inference_mode()
def main(arm, pin):
    from copy import deepcopy

    start = perf_counter()
    cg = src.bounds(8, False)
    rec, s = checked(arm, pin)
    p = old.PUBLIC / (arm + "-search.json")
    records = old.LOCAL / arm / "search.jsonl.gz"
    if p.exists() or records.exists():
        raise FileExistsError("Do not replace an earlier audit")
    writer, counts = emit.restore(arm, rec["release"], "cpu")
    assert counts == rec["parameters"]
    pen = writer.writer.model.paint
    dp = deepcopy(pen).double()
    states = s["hidden"]
    rows = [
        audit(pen, dp, state[None, :], out, tags)
        for state, out, tags in zip(states, s["pictures"], s["decisions"], strict=True)
    ]
    elapsed = speed(pen, states, s["pictures"])
    file = save_rows(records, rows)
    assert list(load_rows(records, file)) == rows
    result = summary(rows)
    cost = src.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    assert all(math.isfinite(result[k]) for k in ["min_gap", "normalization", "max_binary32_error"])
    write(
        p,
        dict(
            arm=arm,
            reentry=pin,
            original=rec["freeze"],
            selection=rec["selection"],
            procedure=old.SEARCH,
            code=sha(__file__),
            ledger=file,
            model=rec["model"],
            parameters=sum(x.numel() for x in pen.parameters()),
            all=result,
            equal_scores=uniform() if arm == "shared" else [],
            draw=summary([x for x in rows if x["draw"]]),
            times=elapsed,
            cost=cost,
        ),
    )
    print("terminal", sha(p), result["same_id"], result["n"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
