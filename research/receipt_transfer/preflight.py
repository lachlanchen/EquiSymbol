"""Actual images, earlier weights, gradients and discarded optimizer steps."""

from __future__ import annotations
import sys

import torch

from research.follow_ink import machine
from research.amount_reader import fit, teach
from . import study as s, contract as l, train
from .train import api


def verify_code(net, images, where):
    old = api.m.Pen()
    old.load_state_dict(api.checked(api.parent()["pen"], api.PAST["pen"]))
    eye = images.device
    old = old.to(eye, memory_format=torch.channels_last).eval()
    with torch.no_grad():
        strips = api.m.sample(fit.norm(images), api.m.window(where))
        new = net.eval()(strips)
        known = old(strips)
        z = torch.cat(
            (known, known.new_full((*known.shape[:-1], len(api.EXTRA)), api.PREFIX)), -1
        )
        change = ((new - new[:, :, :1]) - (z - z[:, :, :1])).abs().max()
        assert change.item() < 0.00025
    net.train()
    return dict(
        strips=strips.size(0),
        frames=strips.size(0) * new.shape[1],
        max_log_odds_change=change.item(),
    )


def derivative(table, device):
    z = (
        torch.linspace(-3.0, 3.0, table.numel(), dtype=torch.float64, device=device)
        .reshape(table.shape)
        .requires_grad_()
    )
    loss = train.partial.partial_nll(z, table)
    (a,) = torch.autograd.grad(loss.sum(), z)
    active = table.any(-1)
    p = z.detach().softmax(-1)
    u = p * table
    expected = (
        p * active.unsqueeze(-1) - u / u.sum(-1, keepdim=True).clamp_min(1e-15)
    ) / active.sum(-1).clamp_min(1)[:, None, None]
    deviation = (a - expected).abs().max().item()
    assert deviation < 1e-14
    return deviation


def main(prepare):
    t, b = train.begin("preflight", prepare, s.R / "preflight.py")
    starts = {}
    checks = {}
    with train.device() as job:
        first = machine.sample(0)
        x, rows, cut, extra = train.corpus(prepare, job.device)
        order = list(range(32)) + list(range(cut, cut + 32))
        x = x[order]
        rows = [rows[i] for i in order]
        cut = 32
        g, labels = teach.index(rows, job.device)
        p, attr = train.cloud(train.model("detector", job), x)
        masks, _, _ = train.partial.support(g, labels, p, rows, cut)
        for key in l.ORDER:
            net = train.model(key, job)
            starts[key] = teach.fingerprint(net)
            more = {}
            if key == "detector":
                step, n, info = train.detector(x, g, labels, cut)
            elif key == "pen":
                more["optics"] = verify_code(net, x[:2], p[:2])
                step, n, info = train.pen(x, rows, g, p)
            else:
                more["gradient_error"] = derivative(masks[key], job.device)
                step, n, info = train.allocation(key, x, rows, g, labels, cut, p, attr)
            opt = torch.optim.AdamW(
                net.parameters(), lr=train.PLANS[key].peak, fused=True
            )
            if key == "pen":
                ids = fit.plan_indices("pen", fit.Plan(2, 192, 0.0005), n, s.cord.SEED)[
                    0
                ]
            else:
                ids = list(range(8)) + list(range(cut, cut + 8))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score, parts = step(net, torch.as_tensor(ids, device=job.device))
            assert torch.isfinite(score) and torch.isfinite(parts).all()
            score.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            ).item()
            assert grad > 0
            opt.step()
            assert teach.fingerprint(net) != starts[key]
            checks[key] = dict(gradient=grad, loss=score.item(), data=info, **more)
            del opt, net, step
            print(key, grad, flush=True)
        assert len({starts[k] for k in api.SYSTEMS}) == 1
        cost = train.final(job, first)
    s.finish(
        "preflight",
        t,
        b | extra,
        split=l.SPLIT,
        prepare=prepare,
        starts=starts,
        order=order,
        checks=checks,
        verified=True,
        **cost,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
