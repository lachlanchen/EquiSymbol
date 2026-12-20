"""Paired action and residual-prediction fits, no visual language weights touched."""

import sys
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save, save_file

from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import project as f
from .project import m, p, d, c, device

BATCH = 256
EPOCHS = 16
SAVE = d.W / "policy"
FIT = d.E / "fit.json"


def contrasts(z):
    """Rows 0..3 and 4..7 are actions on one subject in two languages."""
    if z.ndim != 2 or len(z) % 10:
        raise ValueError("Missing counterpart")
    z = F.normalize(z.detach().float(), dim=-1)
    q = z.reshape(-1, 10, z.shape[-1])
    samples = q[:, :8].reshape(-1, 2, 4, z.shape[-1])
    diff = samples - samples.mean(dim=2, keepdim=True)
    target = torch.zeros_like(q)
    target[:, :8] = F.normalize(diff, dim=-1).flatten(1, 2)
    return target.reshape_as(z)


def schedule(step, total):
    n = max(1, round(total * 0.05))
    if not 1 <= step <= total:
        raise ValueError("Invalid update clock")
    mix = (
        step / n
        if step <= n
        else (0.05 + 0.95 * (1 + math.cos(math.pi * (step - n) / (total - n))) / 2)
    )
    return 1e-3 * mix


def targets(rows, device):
    if len(rows) % 10:
        raise ValueError("Incomplete block")
    for i, r in enumerate(rows):
        if (
            r["i"] != i
            or r["slot"] != i % 10
            or r["task"] != (1, 2, 0, 0, 1, 2, 0, 0, 0, 0)[i % 10]
            or r["family"] != rows[(i // 10) * 10 + (8 if i % 10 >= 8 else 0)]["family"]
        ):
            raise ValueError("Contrast no longer shares its subject")
    return torch.tensor([r["task"] for r in rows], device=device)


def fit(name, x, teacher, y, *, batch=BATCH, epochs=EPOCHS, hidden=m.HIDDEN):
    if (
        name not in p.ROUTES
        or len(x) % batch
        or x.shape != (len(y), 4, teacher.shape[-1])
        or len(teacher) != len(y)
    ):
        raise ValueError("Incorrect inputs")
    torch.manual_seed(d.SEED)
    dev = x.device
    net = m.Intent(x.shape[-1], hidden).to(dev)
    count = sum(v.numel() for v in net.parameters())
    predictor = nn.Linear(hidden, x.shape[-1]).to(dev)
    all_count = count + sum(t.numel() for t in predictor.parameters())
    initial = c.digest(save(net.state_dict()))
    net.centre.copy_(m.scaled(x).mean(dim=0))
    opt = torch.optim.AdamW([*net.parameters(), *predictor.parameters()], lr=0.001)
    mask = torch.arange(len(y), device=dev) % 10 < 8
    steps = len(x) // batch * epochs
    step = 0
    events = []
    clock = torch.Generator().manual_seed(d.SEED)
    for epoch in range(epochs):
        sequence = torch.randperm(len(x), generator=clock)
        epoch_order = c.digest(sequence.numpy().tobytes())
        events0 = []
        for idx in sequence.to(dev).split(batch):
            step += 1
            opt.param_groups[0]["lr"] = schedule(step, steps)
            opt.zero_grad(set_to_none=True)
            logits, h = net(x[idx])
            nll = F.cross_entropy(logits, y[idx])
            keep = mask[idx]
            cos = F.cosine_similarity(predictor(h), teacher[idx])
            aux = ((1 - cos) * keep).sum() / keep.sum().clamp_min(1)
            loss = nll + aux if name == "meaning" else nll
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                [*net.parameters(), *predictor.parameters()], 1.0
            )
            opt.step()
            events0.append(
                torch.stack(
                    [
                        nll.detach(),
                        aux.detach(),
                        (logits.argmax(1) == y[idx]).float().mean(),
                        norm,
                    ]
                )
            )
        buf = torch.stack(events0)
        if not torch.isfinite(buf).all():
            raise ValueError("Numerical failure during action learning")
        supervised, prediction, accuracy, grad = buf.mean(0).tolist()
        events.append(
            dict(
                epoch=epoch + 1,
                order=epoch_order,
                loss=supervised,
                residual=prediction if name == "meaning" else None,
                training_accuracy=accuracy,
                unclipped_gradient=grad,
                lr=opt.param_groups[0]["lr"],
            )
        )
    assert step == steps
    return net.requires_grad_(False).eval(), dict(
        initial=initial,
        examples=len(x),
        steps=step,
        order=events,
        parameters=count,
        optimized=all_count if name == "meaning" else count,
        state_coordinates=net.centre.numel(),
    )


def run(pin):
    start = c.start()
    if FIT.exists() or SAVE.exists():
        raise FileExistsError(FIT)
    torch.set_num_threads(1)
    proj, t = f.release(pin)
    files = {**proj["bindings"], str(f.VECTOR): pin, **c.pins([d.R / "fit.py"])}
    c.verify(files)
    rows = p.roster(t, "train")
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "models"
        folder.mkdir()
        with job(0.78) as info:
            if tuple(info.gpus) != (0,):
                raise ValueError("Single GPU required")
            pre = energy(info.gpus)
            init = device.tick()
            data = f.cache(proj, str(info.device))
            y = targets(rows, info.device)
            z = contrasts(data["typed"])
            assert (
                z[torch.arange(len(z), device=z.device) % 10 < 8].norm(dim=-1) > 0.999
            ).all()
            ready = device.tick()
            results = {}
            for mode in p.ROUTES:
                begun = device.tick()
                net, rec = fit(mode, data["visible"], z, y)
                elapsed = device.tick() - begun
                path = folder / (mode + ".safetensors")
                save_file(net.cpu().state_dict(), path)
                sha = c.sha(path)
                again = m.Intent.restore(path, sha)
                plain = data["visible"][:80].cpu()
                assert net.decide(plain) == again.decide(plain)
                results[mode] = dict(
                    **rec, fit_s=elapsed, weights=sha, bytes=path.stat().st_size
                )
                print("trained", mode, round(elapsed, 3), rec["order"][-1], flush=True)
            end = device.tick()
            post = energy(info.gpus)
            peak = torch.cuda.max_memory_allocated()
            if not peak < 19 * device.GIB:
                raise MemoryError("Device envelope exceeded")
            gpu = dict(
                allocated_peak=peak,
                wall_s=end - init,
                prepare_s=ready - init,
                device=torch.cuda.get_device_name(),
                initial=pre,
                final=post,
                whole_board_j=device.difference(pre, post),
            )
        a, b = results.values()
        if not (
            a["initial"] == b["initial"]
            and a["weights"] != b["weights"]
            and [i["order"] for i in a["order"]] == [i["order"] for i in b["order"]]
        ):
            raise ValueError("Fitting comparison failed")
        c.verify(files)
        folder.rename(SAVE)
    doc = dict(
        bindings=files,
        projection=pin,
        base=proj["gpu"]["base"]["sha256"],
        revision=proj["gpu"]["revision"],
        batch=BATCH,
        threshold=m.THRESHOLD,
        models=results,
        gpu=gpu,
        cost=c.cost(start),
    )
    print("finished", c.save(FIT, doc), flush=True)


def release(pin):
    card = c.read(FIT, pin)
    proj, training = f.release(card["projection"])
    check = {
        **proj["bindings"],
        str(f.VECTOR): card["projection"],
        **c.pins([d.R / "fit.py"]),
    }
    if card["bindings"] != check or card["threshold"] != m.THRESHOLD:
        raise ValueError("Stale policy release")
    c.verify(check)
    return card, training


if __name__ == "__main__":
    run(*sys.argv[1:])
