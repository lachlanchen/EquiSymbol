"""Reset GPU sizing. No answer generation and no checkpoint publication."""

from time import perf_counter
import gc

import torch
import torch.nn.functional as F
import numpy as np
from research.stream_legend import write, sha
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.glyph_law import inputs as src, engine as train


def contrast(arm, head, device):
    if arm == "repeat":
        # The retained continuous pen has no categorical vocabulary.
        return {}
    # Exercise a full and a partial chunk. Use the exact training vocabulary.
    generator = torch.Generator(device=device).manual_seed(99)
    n = 2112
    h = torch.randn(n, 256, generator=generator, device=device, requires_grad=True)
    labels = torch.randint(head.total, (n,), generator=generator, device=device)
    labels[:4] = torch.tensor([0, 255, 256, head.total - 1], device=device)
    result = {}
    if arm == "dense":
        w = head.rows.weight
        for amp in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                reference = F.cross_entropy(head.rows(h).float(), labels, reduction="sum")
                trial = head.study(h, labels)
            errors = []
            for a, b in zip(
                (reference, *torch.autograd.grad(reference, (h, w))),
                (trial, *torch.autograd.grad(trial, (h, w))),
                strict=True,
            ):
                diff = (b - a).abs()
                errors.append(dict(relative_l2=float(diff.norm() / a.norm()), peak=float(diff.max())))
            assert errors[0]["relative_l2"] < 1e-6
            assert max(x["relative_l2"] for x in errors[1:]) < (0.006 if amp else 1e-5)
            result["bf16" if amp else "float32"] = errors
    elif arm == "shared":
        with torch.no_grad():
            logits = head.log_distribution(h[:128])
            error = (logits.logsumexp(-1)).abs().max()
            assert error < 3.0e-6 and torch.equal(logits.argmax(-1), head.choose(h[:128]))
            result = dict(rows=128, classes=head.total, pointwise=True, log_sum=float(error))
    return result


def trial(owner, start):
    out = train.PROBE
    assert not out.exists()
    beginning = energy(owner.gpus)
    plan, cert = train.admit(owner)
    data = train.Batches.open(plan, owner.device)
    probes = {}
    for arm in src.ARMS:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = train.Trainer(data, cert, arm)
        comparison = contrast(arm, model.net.paint, owner.device)
        print("loss check", arm, comparison, flush=True)
        steps = {}
        for k in sorted(set(cert["stress"].values())):
            sums, active, draw = model.update(k)
            target = cert["batches"][str(k)]
            assert active == target["active"] and draw == target["draw"]
            cost, norm = sums.tolist()
            steps[k] = dict(
                active=active,
                draw=draw,
                cost=cost,
                norm=norm,
                allocation=torch.cuda.max_memory_allocated(),
            )
            print(
                "sized",
                arm,
                k,
                round(cost / active, 3),
                round(steps[k]["allocation"] / 2**30, 3),
                flush=True,
            )
        # Sample a fixed spread of the permutation, in the same order per arm.
        indices = np.random.Generator(np.random.PCG64(8125904)).choice(
            len(plan.batch), 128, replace=False
        )
        torch.cuda.synchronize()
        begin = perf_counter()
        for k in indices:
            model.update(int(k))
        torch.cuda.synchronize()
        elapsed = perf_counter() - begin
        estimate = elapsed / len(indices) * len(plan.batch)
        assert all(p.grad is not None for p in model.net.parameters())
        assert all(torch.isfinite(p).all().item() for p in model.net.parameters())
        usage = train.limits(start, 2100)
        probes[arm] = dict(
            check=comparison,
            extremes=steps,
            spread=indices.tolist(),
            seconds=elapsed,
            estimate=estimate,
            usage=usage,
        )
        print("measured", arm, elapsed, estimate, flush=True)
        del model
        check, _ = src.initialized(arm, "cpu")
        assert src.state(check) == cert["variants"][arm]
        del check
    accepted = all(p["estimate"] < 0.90 * 14400 for p in probes.values())
    write(
        out,
        dict(
            source=train.SOURCE,
            code=sha(__file__),
            engine=train.pins(),
            torch=str(torch.__version__),
            probes=probes,
            reset=True,
            admitted=accepted,
            start=beginning,
            end=energy(owner.gpus),
            cost=train.limits(start, 2100),
        ),
    )
    print("terminal", sha(out), accepted, flush=True)


if __name__ == "__main__":
    t = perf_counter()
    with job(0.78) as own:
        trial(own, t)
