"""Learn a repeated visual boundary module from the original training books."""

from __future__ import annotations

from time import perf_counter
from math import cos, pi, ceil
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from equisymbol.visual_subjects import Subject, SubjectLayer, geometry_digest, COUNT
from research.asking_with_ink import train as t, transfer
from research.stream_legend import sha, write, ROOT, EVIDENCE

SEED = 603061
PUBLIC = EVIDENCE / "visual-subjects"
PRIVATE = ROOT / "visual-subjects"
RULE = "eb2c2d675e2821f5567d52683ff2a1b33fc9f66db8d31df51be84698563afa52"
QUERY = "dce3f1f62a299abf122a61074d54c696504c3398f8bef6f28209788d98f2f673"
FIT = PUBLIC / "fit.json"
MODEL = PUBLIC / "subject.safetensors"
FILES = sorted(
    set(
        [
            *t.FILES,
            "research/asking_with_ink/transfer.py",
            "research/visual_subjects/train.py",
            "equisymbol/visual_subjects.py",
        ]
    )
)


def binding():
    previous = transfer.signed(QUERY)
    if sha(PUBLIC / "protocol.md") != RULE:
        raise ValueError("Changed protocol")
    return dict(
        query=QUERY,
        protocol=RULE,
        reader=previous["bindings"]["shared"],
        marks=previous["bank"],
        record=previous["order"],
        original=previous["bindings"]["fit"],
        seed=SEED,
        order_seeds=[t.SEED, t.SEED + 1],
        size=t.SIZE,
        code={p: sha(p) for p in FILES},
    )


def signed(pin):
    note = t.require(FIT, pin)
    assert note["bindings"] == binding()
    assert note["weights"] == sha(MODEL) and note["learned"] == COUNT
    assert note["epochs"] == 2 and len(note["orders"]) == 2
    assert note["step"] == 20728 and sum(x["examples"] for x in note["history"]) == 2651441 * 2
    return note


def schedule(i, total):
    m = ceil(0.04 * total)
    if i <= m:
        return 0.003 * i / m
    return 0.003 * (0.05 + 0.475 * (1 + cos(pi * (i - m) / (total - m))))


def optimizer(model):
    train = list(model.parameters())
    assert sum(p.numel() for p in train if p.requires_grad) == COUNT
    return torch.optim.AdamW(
        [
            dict(params=[x for x in train if x.ndim >= 2], weight_decay=0.02),
            dict(params=[x for x in train if x.ndim < 2], weight_decay=0.0),
        ],
        lr=0.003,
        betas=(0.9, 0.96),
    )


def step(head, opt, data, target, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=target.is_cuda):
        estimates = head(*data)
    cost = t.marginal(estimates, target)
    cost.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        correct = (target == estimates.argmax(-1)[:, None]).any(-1)
        return torch.stack((cost.double().sum(), correct.double().sum(), norm.double()))


def fit(net, model, c, bank, report, start):
    opt = optimizer(net)
    trace = []
    orders = []
    steps = 0
    total = 2 * report["record"]["batches"]
    for epoch, seed in enumerate(report["order_seeds"], 1):
        data = t.Bank(c, model, bank, seed)
        if epoch == 1:
            assert data.info == report["record"]
        assert len(data.offsets) * 2 == total
        orders.append(data.info)
        pending = []
        for j, args in enumerate(data.offsets, 1):
            steps += 1
            lr = schedule(steps, total)
            features, label = data.batch(*args)
            pending.append(step(net, opt, features, label, lr))
            if len(pending) == 256 or j == len(data.offsets):
                stats = torch.stack(pending).cpu().numpy()
                if not np.isfinite(stats).all():
                    raise ArithmeticError("Nonfinite optimization")
                count = args[-1] - data.offsets[j - len(pending)][1]
                row = dict(
                    first=steps - len(pending) + 1,
                    last=steps,
                    epoch=epoch,
                    examples=count,
                    nll=float(stats[:, 0].sum()),
                    exact=int(stats[:, 1].sum()),
                    lr=lr,
                    max_norm=float(stats[:, 2].max()),
                    time=perf_counter() - start,
                )
                trace.append(row)
                print(
                    "learn",
                    steps,
                    total,
                    round(row["nll"] / count, 4),
                    round(row["exact"] / count, 4),
                    round(row["time"], 2),
                    flush=True,
                )
                pending.clear()
                t.admission(start)
        del data
    assert steps == total
    assert sum(x["examples"] for x in trace) == len(c.rows) * 2
    assert not any(p.grad is not None for p in model.layer.parameters())
    return orders, trace, steps


def execute(protocol):
    start = perf_counter()
    t.cuda()
    assert protocol == RULE and __debug__
    assert not FIT.exists() and not MODEL.exists()
    lock = binding()
    c, alphabet = t.training()
    with t.job(0.78) as owner:
        assert owner.world == 1
        b = t.energy(owner.gpus)
        model = t.reader(lock["reader"], owner.device)
        proof = geometry_digest(model)
        bank, auth = t.physical(model, alphabet)
        assert auth == lock["marks"]
        torch.manual_seed(SEED)
        head = SubjectLayer().to(owner.device)
        orders, trace, steps = fit(head, model, c, bank, lock, start)
        assert geometry_digest(model) == proof and binding() == lock
        weights = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
        assert all(torch.isfinite(v).all() for v in weights.values())
        weights["optics"] = torch.tensor(list(proof), dtype=torch.uint8)
        save_file(weights, str(MODEL))
        h = sha(MODEL)
        actual = Subject.load(model, MODEL, h).head.state_dict()
        assert all(torch.equal(v, actual[k]) for k, v in head.state_dict().items())
        a = t.energy(owner.gpus)
        write(
            FIT,
            dict(
                bindings=lock,
                orders=orders,
                history=trace,
                step=steps,
                epochs=2,
                learned=COUNT,
                reader=model.layer.size(),
                projection=proof.hex(),
                weights=h,
                bytes=MODEL.stat().st_size,
                before=b,
                after=a,
                cost=t.admission(start),
            ),
        )
        print("terminal", sha(FIT), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
