"""Fit the automatic choice of optical measurements with no language answers."""

from __future__ import annotations
import os
import sys
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from equisymbol.one_field import Layout, ROUTER
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha
from research.train_stream_glance import signature
from . import common as c, pictures as pages

OUT = c.PUBLIC / "choice.json"
FILE = c.PRIVATE / "choice.safetensors"
SOURCE = "research/one_field/layout.py"
SEED = 603170
EPOCHS = 20


def binding(material):
    if not __debug__ or sha(pages.OUT) != material:
        raise ValueError("Require the layout training set")
    return dict(
        **c.bind(c.RULE, SOURCE, *pages.CODE),
        data=material,
        seed=SEED,
        passes=EPOCHS,
        torch=str(torch.__version__),
    )


def restore(pin, device):
    if not pin or sha(OUT) != pin:
        raise ValueError("Wrong automatic choice of camera")
    r = read(OUT)
    if (
        r["bindings"] != binding(r["bindings"]["data"])
        or sha(FILE) != r["weights"]
        or r["updates"] != 1280
    ):
        raise ValueError("Invalid detector files")
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        model = Layout()
        model.load_state_dict(load_file(FILE), strict=True)
    return model.eval().requires_grad_(False).to(device)


def perturb(x, rng):
    values = torch.rand((2, len(x), 1, 1, 1), device=x.device, generator=rng)
    contrast = 0.6 + values[0] * 0.6
    floor = values[1] * 0.12
    noise = torch.randn(x.shape, device=x.device, generator=rng)
    return (contrast * x + floor + 0.015 * noise).clamp_(0, 1)


def epoch(model, opt, data, target, prng, rng):
    order = prng.permutation(len(data)).astype("<i8")
    groups = torch.from_numpy(order).to(data.device).split(64)
    scores = []
    for group in groups:
        opt.zero_grad(set_to_none=True)
        prediction = model(perturb(data[group], rng))
        loss = F.binary_cross_entropy_with_logits(prediction, target[group])
        loss.backward()
        opt.step()
        scores.append(loss.detach())
    vals = torch.stack(scores)
    if not torch.isfinite(vals).all():
        raise ArithmeticError("Non-finite layout loss")
    return dict(
        sha=sha256(order.tobytes()).hexdigest(),
        batches=len(groups),
        mean=vals.mean().item(),
        peak=vals.max().item(),
    )


def main(material):
    os.umask(0o077)
    _, t = c.setup([OUT, FILE], cpu=False)
    b = binding(material)
    values = pages.checked(material)
    with job(0.67) as owner:
        assert owner.world == 1
        device = owner.device
        before = energy(owner.gpus)
        torch.manual_seed(SEED)
        npgen = np.random.Generator(np.random.PCG64(SEED))
        gen = torch.Generator(device=device).manual_seed(SEED)
        net = Layout().to(device)
        initial = signature(net)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01, fused=True)
        data = torch.from_numpy(values).to(device).unsqueeze(1).float() / 255
        target = (torch.arange(len(values), device=device) >= pages.N).float()
        history = []
        for k in range(EPOCHS):
            block = epoch(net, opt, data, target, npgen, gen)
            history.append(block)
            if (k + 1) % 5 == 0:
                print("epoch", k + 1, block["mean"], flush=True)
            c.device_cost(t)
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(x) for x in data.split(64)])
            assert torch.isfinite(logits).all() and signature(net) != initial
            good = (logits > 0) == target.bool()
            training = [int(x.sum()) for x in good.split(pages.N)]
            cpu = net.cpu()
            save_file(cpu.state_dict(), FILE)
            saved = Layout().eval()
            saved.load_state_dict(load_file(FILE), strict=True)
            assert signature(cpu) == signature(saved)
            assert torch.equal(logits, torch.cat([saved.to(device)(x) for x in data.split(64)]))
        after = energy(owner.gpus)
        cost = c.device_cost(t)
        assert b == binding(material)
        write(
            OUT,
            dict(
                bindings=b,
                initial=initial,
                epochs=history,
                examples=len(values) * EPOCHS,
                updates=sum(x["batches"] for x in history),
                weights=sha(FILE),
                bytes=FILE.stat().st_size,
                parameters=ROUTER,
                fit_correct=training,
                n_per_camera=pages.N,
                energy=[before, after],
                cost=cost,
            ),
        )
        assert signature(cpu) == signature(restore(sha(OUT), "cpu"))
        print("terminal choice", training, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
