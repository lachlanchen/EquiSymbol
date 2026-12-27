"""Learn to ignore the optical scale. Keep every other layer fixed."""

import sys
import numpy as np
from safetensors.torch import load_file, save
import torch
from torch import nn
from equisymbol.ink_span import eye
from research.ink_span import scan, optics as o
from . import study as g
from .study import c, s


def transform(x):
    n, h, w = x.shape
    assert h == 32
    src = x[:, None].float()
    # Interpolate only along the vertical coordinate. No resampling of class,
    # point, offset or width labels is needed.
    scale = 0.94 + 0.12 * torch.rand(n, 1, 1, device=src.device)
    dy = 4 * torch.rand(n, 1, 1, device=x.device) - 2
    index = torch.arange(h, device=x.device)[None, :, None]
    y = (index - 15.5 - dy) / scale + 15.5
    i = y.floor().long()
    a = y - i

    def at(t):
        val = torch.gather(src[:, 0], 1, t.clamp(0, h - 1).expand(n, h, w))
        return val * ((t >= 0) & (t < h))

    return ((1 - a) * at(i) + a * at(i + 1)).round().clamp_(0, 255).byte()


@torch.no_grad()
def inspect(network, old, extra):
    details = o.assess(network, old, "cuda")
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(g.SEED + 7000)
        for face in range(12):
            unit = []
            for _ in range(16):
                view = o.batch(extra, style=face, noise=False)
                _, scores = o.cost(network, view)
                unit.append(scores)
            details[str(face + 4)] = dict(
                zip(details["0"], torch.stack(unit).mean(0).tolist(), strict=True)
            )
    return details


def main(apin, src):
    t, b = g.begin(
        "fit",
        g.R / "fit.py",
        g.receipt("views"),
        s.file("scan"),
        s.R / "scan.py",
        s.R / "optics.py",
        s.S / "eye.py",
        s.EYE,
        gpu=True,
    )
    app = g.read("views", apin)
    previous = s.load("scan", src)
    assert (
        previous["passed"]
        and previous["alphabet"] == app["alphabet"]
        and app["columns"] == previous["n"]
    )
    meta = s.load("alphabet", app["alphabet"])
    start = s.energy()
    torch.manual_seed(g.SEED)
    old = o.Bank.load(meta, "cuda")
    with np.load(c.check(g.W / "views.npz", app["state"]), allow_pickle=False) as z:
        extra = o.Bank(**{k: torch.from_numpy(z[k]).cuda() for k in z})
    model = nn.ModuleDict(dict(eye=eye.Eye(meta["n"]), regions=eye.Regions()))
    original = load_file(c.check(s.EYE, previous["state"]))
    model.load_state_dict(original, strict=True)
    model.cuda().eval()
    model.eye.trunk.to(memory_format=torch.channels_last)
    model.regions.requires_grad_(False)
    model.eye.basis.requires_grad_(False)
    before = inspect(model.eye, old, extra)

    def step(i):
        if not i % 4:
            batch = o.batch(old)
        else:
            # Randomness is independent of sampled content and any answer.
            face = int(torch.randint(12, ()).item())
            batch = o.batch(extra, style=face)
            batch["gray"] = transform(batch["gray"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return o.cost(model.eye, batch)

    log = scan.run(model.eye, step, 4096, 0.0005, 256)
    assert all(v["mean"][7] >= 1 - 1e-7 for v in log)
    frozen = model.cpu().eval().state_dict()
    state = c.install(
        g.EYE, lambda fd: fd.write(save({k: v.contiguous() for k, v in frozen.items()}))
    )
    new = load_file(g.EYE)
    assert set(new) == set(original) == set(frozen)
    changes = [k for k in new if not torch.equal(original[k], new[k])]
    assert changes and all(k.startswith("eye.") and k != "eye.basis" for k in changes)
    assert all(torch.equal(frozen[k], new[k]) for k in new)
    check = nn.ModuleDict(dict(eye=eye.Eye(meta["n"]), regions=eye.Regions()))
    check.load_state_dict(new)
    assert eye.count(check.eye) == previous["parameters"]["eye"]
    after = inspect(check.cuda().eval().eye, old, extra)
    print(
        "Original and transferred synthetic accuracy",
        [(k, before[k]["shape"], after[k]["shape"]) for k in before],
        flush=True,
    )
    g.publish(
        "fit",
        t,
        b,
        views=apin,
        scan=src,
        state=state,
        previous=previous["state"],
        changed=changes,
        parameters=previous["parameters"],
        steps=4096,
        lines=4096 * o.LINES,
        marks=4096 * o.LINES * o.SIZE,
        seed=g.SEED,
        logs=log,
        before=before,
        after=after,
        device=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
