"""First training update only. Check factors, rounding and the production call path."""

import sys

import torch
from safetensors.torch import load_file

from research.visual_dialogue import blocks, prepare, learn
from research.ink_prediction import bank, learner, study as old
from research.reading_field import study as device
from equisymbol.visual_dialogue import network
from . import study as s, fit


@torch.inference_mode()
def first(net, turns, prior):
    seq, stats = learner.order(turns)
    if stats != prior["order"]:
        raise ValueError("History ordering")
    learner.suffix_only(net)
    cases = 0
    hidden = []
    labels = []
    with blocks.reader(
        bank.CACHE / blocks.file(0),
        prior["blocks"][0]["block"],
        0,
        seq[: blocks.STRIDE],
    ) as f:
        for j, ids in enumerate(seq[0]):
            x, pos, teacher, q, y = bank.load(
                f, turns, 0, j, ids, net.lm_head.weight.device
            )
            states = network.complete(net.model, x, pos)
            h, z, _ = learner.select(states, q, y)
            hidden.append(h)
            labels.append(z)
            cases += len(q)
    if cases != learn.EFFECTIVE:
        raise ArithmeticError("Partial first training step")
    return torch.cat(hidden), torch.cat(labels)


def compare(net, transform, x, label):
    W = net.lm_head
    # Materialise a dense update by independent host arithmetic and compare
    # every score on the training slice. There is no dense update at deployment.
    uu, vv, b = [
        t.cpu().double() for t in (transform.left, transform.right, transform.bias)
    ]
    y = x.cpu().double()
    dense = (y @ (torch.eye(len(b), dtype=y.dtype) + uu @ vv) + b).to(x.device)
    state = transform.corrected(x)
    error = (dense - state.double()).abs()
    if not torch.allclose(state.double(), dense, rtol=3e-5, atol=3e-4):
        raise ArithmeticError("Factorized and dense updates do not match")
    summary = dict(
        shape=list(x.shape),
        entries=x.numel(),
        max_state_error=float(error.max()),
        rounded_differences=int((dense.to(x.dtype) != state.to(x.dtype)).sum()),
        scores=0,
        score_differences=0,
        max_score_change=0.0,
        prediction_differences=0,
        actual_hits=0,
        dense_hits=0,
        original_hits=0,
        hook_exact=True,
        restored_exact=True,
        repartition_state_max=0.0,
        repartition_bfloat16_changes=0,
        repartition_score_changes=0,
        repartition_winner_changes=0,
    )
    for k in range(0, len(x), 32):
        q = slice(k, k + 32)
        base = W(x[q])
        # The hook sees this block, not the concatenation of all requests.
        # Require exact equality at the same shape. Also measure the effect
        # of changing GEMM dimensions as a distinct numerical intervention.
        separate = transform.corrected(x[q])
        approx = W(separate.to(x.dtype))
        together = W(state[q].to(x.dtype))
        delta = float((separate - state[q]).abs().max())
        summary["repartition_state_max"] = max(summary["repartition_state_max"], delta)
        if not torch.allclose(separate.double(), dense[q], rtol=3e-5, atol=3e-4):
            raise ArithmeticError("Factorization changed when partitioned")
        summary["repartition_bfloat16_changes"] += int(
            (separate.to(x.dtype) != state[q].to(x.dtype)).sum()
        )
        direct = W(dense[q].to(x.dtype))
        with transform.enable(net):
            active = W(x[q])
        if not torch.equal(approx, active):
            raise ArithmeticError("Input correction and active head disagree")
        if not torch.equal(base, W(x[q])):
            raise ArithmeticError("Base head was not restored")
        summary["repartition_score_changes"] += int((active != together).sum())
        summary["scores"] += active.numel()
        summary["score_differences"] += int((active != direct).sum())
        summary["max_score_change"] = max(
            summary["max_score_change"],
            float((active.float() - direct.float()).abs().max()),
        )
        a, d, r = [learn.panel_logits(v).argmax(-1) for v in (active, direct, base)]
        summary["repartition_winner_changes"] += int(
            (a != learn.panel_logits(together).argmax(-1)).sum()
        )
        summary["prediction_differences"] += int((a != d).sum())
        summary["actual_hits"] += int((a == label[q]).sum())
        summary["dense_hits"] += int((d == label[q]).sum())
        summary["original_hits"] += int((r == label[q]).sum())
    return summary


def main(pin):
    start = s.begin("replay", True)
    record = s.read("fit", pin)
    stats = s.read("statistics", record["statistics"])
    prefix = old.read("prefix", stats["prefix"])
    binds = record["bindings"] | s.bind(s.path("fit"), s.R / "replay.py")
    checks = {}
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        with device.restore(old.FOLDER, gpu) as (net, proc), torch.inference_mode():
            prepare.address(proc)
            x, y = first(net, cache.turns, prefix)
            for arm in s.FITS:
                p = s.trained(arm)
                info = record["models"][arm]
                t = fit.valid(p, info).to(x.device)
                if not torch.equal(t.bias.cpu(), load_file(p)["bias"]):
                    raise ArithmeticError("Reloaded intercept mismatch")
                binds[str(p)] = info["file"]
                checks[arm] = compare(net, t, x, y)
                print(arm, checks[arm], flush=True)
    assert len(x) == len(y) > 0
    s.publish(
        "replay",
        start,
        binds,
        training_cases=learn.EFFECTIVE,
        sites=len(x),
        models=checks,
        fit=pin,
        preflight=stats["preflight"],
        passed=True,
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
