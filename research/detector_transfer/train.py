"""Learn to use detector observations, with or without exposure to this image."""

import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from research import stream_runtime
from research.follow_ink import machine
from research.amount_reader import strips, teach as t, fit
from research.amount_reader.fit import norm, N_PRINT, neighbours
from equisymbol.visual_dialogue import amount_lens as m, occupancy
from . import study as s, teachers, folds
from .study import c


def view(arm, obs, rows, device):
    data = obs["observed"][arm]
    src = c.check(s.CACHE / (arm + ".npz"), data["file"])
    with np.load(src, allow_pickle=False) as raw:
        geo = torch.tensor(raw["centres"], device=device)
        attr = torch.tensor(raw["attr"], device=device)
        order = raw["omitted"].tolist()
    assert order == [folds.teacher(i, arm) for i in folds.assign(rows)]
    assert s.signature(order) == data["ownership"]
    assert geo.shape == (len(rows), m.SITES, 5) and attr.shape == (
        len(rows),
        m.SITES,
        m.FEATURES,
    )
    return geo, attr


def choose(g, p):
    scores = t.overlap(m.boxes(g), m.boxes(p))
    iou, j = scores.max(-1)
    back = scores.argmax(1).gather(1, j)
    mutual = (back == torch.arange(g.shape[1], device=g.device)[None]) & (iou >= 0.5)
    measured = p.gather(1, j[..., None].expand(-1, -1, 5))
    return torch.where(mutual[..., None], measured, g), mutual


def training_strips(images, rows, g, p):
    chosen, changed = choose(g, p)
    take = []
    labels = []
    for i, row in enumerate(rows):
        for j, word in enumerate(row["candidates"]):
            if word["geometry"] is not None:
                take.append(i * chosen.size(1) + j)
                labels.append(word["amount"])
    crop = []
    for u, v in zip(images.split(24), chosen.split(24), strict=True):
        raw = m.sample(u.float() / 255, m.window(v))
        crop.append((raw[:, 0] * 255).round().byte())
    index = torch.tensor(take, device=images.device)
    return (
        torch.cat(crop).index_select(0, index),
        labels,
        int(changed.flatten()[index].sum()),
    )


def strip_batches(images, rows, g, p):
    real, labels, n = training_strips(images, rows, g, p)
    fake, more = strips.examples(N_PRINT)
    seq = labels + more
    X = torch.cat([real, torch.from_numpy(fake).to(images.device)])
    Y, L = [torch.as_tensor(x, device=images.device) for x in strips.codes(seq)]

    def step(net, ids):
        x = strips.distort(norm(X.index_select(0, ids)[:, None]))
        legal = Y.index_select(0, ids)
        count = L.index_select(0, ids)
        z = net(x)
        ll = F.log_softmax(z, dim=-1).transpose(0, 1).contiguous()
        bits = F.ctc_loss(
            ll, legal, torch.full_like(count, z.shape[1]), count, reduction="none"
        )
        # Record nats per visible symbol before dividing the batch.
        v = bits / count
        h = len(ids) // 2
        return v.mean(), torch.stack([v[:h].mean(), v[h:].mean()])

    return (
        step,
        len(real),
        {
            "detail_fields": ["photograph_nats_per_mark", "new_print_nats_per_mark"],
            "real_strips": len(real),
            "predicted": n,
            "order": s.signature(labels),
            "new_prints": N_PRINT,
            "new_labels": c.digest(c.orjson.dumps(more)),
            "new_pixels": c.digest(fake.tobytes()),
        },
    )


def role_batches(images, g, labels, p, att):
    assigned, closer = t.targets(g, labels, p)
    assert occupancy.legal(assigned).all().item()

    def step(net, ids):
        crop, coord, attr = neighbours(
            images.index_select(0, ids),
            p.index_select(0, ids),
            att.index_select(0, ids),
        )
        choice, coarse = net(crop, coord, attr)
        correct = assigned.index_select(0, ids)
        secondary = closer.index_select(0, ids)
        task = occupancy.loss(choice, correct, joint=False).mean() / m.D
        cost = F.cross_entropy(coarse.transpose(1, 2), secondary, reduction="none")
        factor = 1 + 3 * (secondary > 0)
        aux = (cost * factor).sum() / factor.sum()
        hit = (choice.detach().argmax(-1) == correct).float().mean()
        return task + 0.25 * aux, torch.stack([task, aux, hit])

    return (
        step,
        len(images),
        {
            "detail_fields": [
                "allocation_nats_per_field",
                "local_weighted_nats",
                "unrestricted_training_hit",
            ],
            "positive_supervision": (assigned > 0).sum(0).tolist(),
            "addresses": c.digest(assigned.cpu().numpy().tobytes()),
            "proposal_ink": c.digest(
                p.cpu().numpy().tobytes() + att.cpu().numpy().tobytes()
            ),
        },
    )


def matched(compared, check):
    for key in ("plan", "init", "steps", "images", "draws", "parameters"):
        assert compared[key] == check[key]
    for key in ("order", "real_strips", "new_labels", "new_pixels"):
        assert compared["inputs"].get(key) == check["inputs"].get(key)


def main(name, source_pin, counterpart=None):
    if name not in s.PARTS:
        raise ValueError(name)
    role, arm = name.split("-")
    kind = "independent" if role == "assign" else "pen"
    start = s.begin(name, True)
    teachers.configure()
    data, b = s.read("observations", source_pin)
    b.update(s.bind(s.R / "train.py"))
    if role == "pen":
        b.update(c.pins(strips.TYPES))
    if arm == "outside":
        check, w = s.read(role + "-inside", counterpart)
        assert check["observations"] == source_pin
        b.update(w)
    elif counterpart is not None:
        raise ValueError("Premature dependency")
    if s.weight(name).exists():
        raise FileExistsError(name)
    with stream_runtime.job(0.94) as job:
        assert job.gpus == (0,)
        first = machine.sample(0)
        images, rows, u = t.data(s.SOURCE, job.device)
        p, attr = view(arm, data, rows, job.device)
        g, cats = t.index(rows, job.device)
        if role == "pen":
            step, n, info = strip_batches(images, rows, g, p)
        else:
            step, n, info = role_batches(images, g, cats, p, attr)
        output, history = fit.learn(
            kind, teachers.model(kind, job.device), job, step, n, info, fit.CONFIG[kind]
        )
        torch.cuda.synchronize()
        end = machine.sample(0)
        gpu = job.usage()
    if arm == "outside":
        matched(history, check)
    c.verify(b | u)
    h = c.install(s.weight(name), lambda fd: fd.write(output))
    assert h == c.digest(output)
    loaded = fit.make(kind)
    loaded.load_state_dict(load_file(s.weight(name)), strict=True)
    s.weight(name).chmod(0o644)
    s.publish(
        name,
        start,
        b | u,
        observations=source_pin,
        condition=arm,
        role=role,
        weights=h,
        bytes=len(output),
        seed=s.SEED,
        order_seed=s.old.SEED,
        optimiser_seed=s.old.SEED + 1,
        gpu=gpu,
        energy=[first, end],
        board_j=machine.consumed(first, end),
        **history,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
