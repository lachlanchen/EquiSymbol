"""Check every GPU bucket and then compare actual interleaved conversations."""

from collections import Counter
from pathlib import Path
import sys

import torch
from torch.nn.functional import scaled_dot_product_attention

from equisymbol.visual_dialogue import continuous as fast, layout, surface
from research.visual_replay import trial as prior
from research.visual_dialogue import common as c, device

E = c.BASE / "continuous-ink"
W = c.HOME / "continuous-ink"
R = Path("research/continuous_ink")
SEED = 1200391
RULE = "163bdb05687fcc1dbd2150d420e4090a40e15ee9611fdd063a350c7a9b9f5e1b"


def lengths():
    return sorted(
        {2, 31, 64, 127}
        | {
            i + j
            for i in range(0, fast.CAPACITY, fast.BLOCK)
            for j in (1, fast.BLOCK // 2, fast.BLOCK)
        }
    )


def random_checks(d):
    generator = torch.Generator(device=d).manual_seed(SEED)

    def noise(*shape):
        return torch.randn(*shape, device=d, dtype=torch.bfloat16, generator=generator)

    result = []
    short = torch.tensor([0, 1], device=d, dtype=torch.int32)
    for n in lengths():
        long = torch.tensor([0, n], device=d, dtype=torch.int32)
        cap = fast.ceiling(n)
        q = noise(1, 16, 1, 128)
        cache = noise(2, cap, 8, 128)
        k, v = [item[:n].transpose(0, 1).contiguous().unsqueeze(0) for item in cache]
        opt = dict(enable_gqa=True, scale=128**-0.5)
        kernel = (
            torch._fused_sdp_choice(q, k, v, **opt)
            if hasattr(torch, "_fused_sdp_choice")
            else -1
        )
        target = scaled_dot_product_attention(q, k, v, **opt).reshape(-1)

        def read():
            return fast.variable(
                q, cache[0], cache[1], short, long, opt["scale"]
            ).flatten()

        actual = read()
        cache[:, n:].fill_(-47.5)
        other = read()
        if target.shape != actual.shape or not torch.isfinite(actual).all():
            raise ValueError("Bad attention geometry or nonfinite output")
        delta = (actual.float() - target.float()).abs()
        result.append(
            dict(
                n=n,
                cap=cap,
                reference_dispatch=int(kernel),
                count=delta.numel(),
                errors=int((delta != 0).sum()),
                max_abs=delta.max().item(),
                padding_equal=torch.equal(actual, other),
            )
        )
    return result


def certify(rows):
    return [x["n"] for x in rows] == lengths() and all(
        x["count"] == 2048
        and x["cap"] == fast.ceiling(x["n"])
        and x["errors"] == 0
        and x["max_abs"] == 0
        and x["padding_equal"]
        for x in rows
    )


def kernel(pin):
    if pin != RULE:
        raise ValueError("Wrong registered design")
    path = E / "attention.json"
    if path.exists():
        raise FileExistsError(path)
    tick = c.start()
    refs = {
        str(E / "protocol.md"): pin,
        **c.pins(
            [
                c.M / "continuous.py",
                c.M / "flow.py",
                R / "check.py",
                c.R / "device.py",
                "research/stream_runtime.py",
            ]
        ),
    }
    c.verify(refs)
    with device.job(0.78) as job:
        assert job.gpus == (0,)
        before = device.energy(job.gpus)
        rows = random_checks(job.device)
        device.tick()
        gpu = job.usage()[0]
        if gpu["peak"] > 19 << 30:
            raise MemoryError("GPU budget exceeded")
        after = device.energy(job.gpus)
        gpu.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            before=before,
            after=after,
            joules=device.difference(before, after),
        )
    c.verify(refs)
    passed = certify(rows)
    result = dict(
        bindings=refs,
        seed=SEED,
        rows=rows,
        passed=passed,
        gpu=gpu,
        elements=sum(x["count"] for x in rows),
        errors=sum(x["errors"] for x in rows),
        dispatch=Counter(str(x["reference_dispatch"]) for x in rows),
        cost=c.cost(tick),
    )
    print(
        "attention",
        passed,
        c.save(path, result),
        result["dispatch"],
        result["errors"],
        flush=True,
    )


def make(trunk, arm, info, proc, detector):
    ordinary, seg, setup = prior.make(trunk, arm, info, proc, detector)
    t = device.tick()
    mem = torch.cuda.memory_allocated()
    fused = fast.Reader(ordinary)
    measure = dict(
        build_s=device.tick() - t,
        graphs=len(fused.program.graphs),
        additional_live_bytes=torch.cuda.memory_allocated() - mem,
        workspace_bytes=fused.program.slots.nbytes,
    )
    assert measure["graphs"] == 32
    return seg, fused, dict(segmented=setup, continuous=measure)


def accepted(rows):
    return all(
        {"city", "translate", "photo", "second"} <= v["comparisons"].keys()
        and all(
            x["exact"]
            and x["positions_equal"]
            and x["comparisons"] > 0
            and x["n_same"] == x["comparisons"]
            and x["max_abs"] == 0
            for x in v["comparisons"].values()
        )
        for v in rows.values()
    ) and set(rows) == set(prior.ARMS)


def prerequisites(pin):
    path = E / "attention.json"
    doc = c.read(path, pin)
    c.verify(doc["bindings"])
    if not (
        doc["passed"]
        and certify(doc["rows"])
        and doc["gpu"]["torch"] == torch.__version__
        and doc["bindings"][str(E / "protocol.md")] == RULE
    ):
        raise ValueError("This kernel has not passed")
    previous, refs, info = prior.inputs(prior.RULE, prior.SINGLE)
    c.verify(refs)
    # The previous signed ledger already binds the processor and fonts.
    refs = {
        str(path): pin,
        **doc["bindings"],
        str(prior.single.STUDY): prior.SINGLE,
        **c.pins(
            [
                prior.R / "trial.py",
                c.R / "single.py",
                c.M / "network.py",
                c.M / "session.py",
                c.M / "surface.py",
                c.M / "layout.py",
            ]
        ),
    }

    return previous, refs, info


def trial(pin):
    t = c.start()
    path = E / "trial.json"
    if path.exists():
        raise FileExistsError(path)
    _, refs, info = prerequisites(pin)
    gpu, results = {}, {}
    with device.open_reader(gpu) as trunk:
        proc = device.pp.processor()
        sensor = layout.detector(trunk.device)
        surface.partner()
        for arm in prior.ARMS:
            seg, fused, cost = make(trunk, arm, info, proc, sensor)
            rows = prior.interleave(seg, fused)
            results[arm] = dict(program=cost, comparisons=rows)
            del seg, fused
            print(
                arm,
                cost,
                {k: (v["exact"], v["max_abs"]) for k, v in rows.items()},
                flush=True,
            )
    c.verify(refs)
    ok = accepted(results)
    record = dict(
        bindings=refs, gpu=gpu, cost=c.cost(t), groups=results, passed=ok, attention=pin
    )
    print("conversations", ok, c.save(path, record), flush=True)


if __name__ == "__main__":
    {"attention": kernel, "trial": trial}[sys.argv[1]](*sys.argv[2:])
