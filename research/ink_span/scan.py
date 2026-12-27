"""Train the camera and the question separator without any book or test answers."""

from time import perf_counter
import sys
import torch
from torch import nn
from safetensors.torch import save, load_file
from equisymbol.ink_span import eye
from . import optics as o, study as s
from .study import c


def run(learner, compute, n, peak, interval):
    opt = torch.optim.AdamW(
        learner.parameters(), lr=peak, weight_decay=0.01, fused=True
    )
    stages = []
    trace = []
    learner.train()
    start = perf_counter()
    for i in range(n):
        opt.param_groups[0]["lr"] = o.rate(i, n, peak)
        opt.zero_grad(set_to_none=True)
        loss, counts = compute(i)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(learner.parameters(), 5.0)
        opt.step()
        trace.append(torch.cat((counts, norm.detach().reshape(1))))
        if i == 0 or (i + 1) % interval == 0 or i + 1 == n:
            log = torch.stack(trace).float().cpu()
            if not torch.isfinite(log).all():
                raise FloatingPointError(f"Unstable gradient or loss before {i+1}")
            rec = dict(
                step=i + 1,
                elapsed=perf_counter() - start,
                mean=log.mean(0).tolist(),
                max_norm=log[:, -1].max().item(),
            )
            stages.append(rec)
            trace = []
            print(
                "step",
                i + 1,
                "sec",
                round(rec["elapsed"], 2),
                "mean",
                [round(x, 4) for x in rec["mean"]],
                flush=True,
            )
    learner.eval()
    return stages


def main(pin):
    t, b = s.begin(
        "scan",
        s.file("alphabet"),
        s.R / "optics.py",
        s.R / "scan.py",
        s.S / "eye.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    meta = s.load("alphabet", pin)
    assert not s.EYE.exists()
    start = s.energy()
    torch.manual_seed(s.SEED)
    data = o.Bank.load(meta, "cuda")
    vision = eye.Eye(meta["n"]).cuda()
    vision.trunk.to(memory_format=torch.channels_last)

    def optical(step):
        inp = o.batch(data)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return o.cost(vision, inp)

    logs = run(vision, optical, o.STEPS, 0.003, 256)
    assert all(abs(r["mean"][7] - 1) < 1e-7 for r in logs)
    frozen = vision.keys().detach()
    region = eye.Regions().cuda()

    def locate(step):
        return o.region_loss(region, data, frozen, (128, 192, 256, 320)[step % 4])

    section = run(region, locate, o.STEPS_LAYOUT, 0.002, 256)
    weights = nn.ModuleDict(dict(eye=vision, regions=region)).cpu().eval()
    state = c.install(
        s.EYE,
        lambda out: out.write(
            save({k: v.contiguous() for k, v in weights.state_dict().items()})
        ),
    )
    fresh = nn.ModuleDict(dict(eye=eye.Eye(meta["n"]), regions=eye.Regions()))
    fresh.load_state_dict(load_file(s.EYE))
    assert all(
        torch.equal(v, fresh.state_dict()[k]) for k, v in weights.state_dict().items()
    )
    fresh = fresh.cuda().eval()
    results = o.assess(fresh.eye, data, "cuda")
    print("Synthetic lines", results, flush=True)
    ok = all(
        results[f]["f1"] >= 0.95 and results[f]["shape"] >= 0.85 for f in ("0", "1")
    )
    s.publish(
        "scan",
        t,
        b,
        alphabet=pin,
        state=state,
        bytes=s.EYE.stat().st_size,
        device=s.measure(start),
        seed=s.SEED,
        n=meta["n"],
        parameters={k: eye.count(model) for k, model in weights.items()},
        counts=dict(
            lines=o.STEPS * o.LINES,
            marks=o.STEPS * o.LINES * o.SIZE,
            regions=o.STEPS_LAYOUT * 32,
            per_validation_face=16 * o.LINES * o.SIZE,
        ),
        camera=logs,
        layout=section,
        validation=results,
        passed=ok,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
