"""One terminal detector, one pen, and two matched allocation laws."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import sys
from time import perf_counter

import cv2
import numpy as np
from safetensors.torch import save, load_file
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import amount_lens as m, occupancy
from research import stream_runtime
from research.follow_ink import machine
from . import strips, teach as t, study as s
from .study import c


@dataclass(frozen=True)
class Plan:
    n: int
    batch: int
    peak: float


CONFIG = {
    "detector": Plan(8400, 16, 0.0022),
    "pen": Plan(8000, 192, 0.0017),
    "independent": Plan(3600, 16, 0.0011),
    "joint": Plan(3600, 16, 0.0011),
}
HEADS = ("independent", "joint")
N_PRINT = 32768
ROLL = 0.990


def rate(plan, j):
    warm = plan.n // 20
    if j < warm:
        return plan.peak * (0.02 + 0.98 * (j + 1) / warm)
    return plan.peak * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (j + 1 - warm) / (plan.n - warm)))
    )


def plan_indices(arm, plan, data_count, seed):
    """All sampling is decided before the first optimizer call."""
    rng = np.random.default_rng(seed)

    def draw(n, b):
        k = plan.n * b
        return np.concatenate([rng.permutation(n) for _ in range(math.ceil(k / n))])[
            :k
        ].reshape(plan.n, b)

    if arm == "pen":
        h = plan.batch // 2
        return np.concatenate(
            (draw(data_count, h), data_count + draw(N_PRINT, h)), axis=1
        )
    return draw(data_count, plan.batch)


def weights(arm):
    if arm not in CONFIG:
        raise ValueError(arm)
    return s.WEIGHTS / (arm + ".safetensors")


def checked(arm, pin, source):
    r, b = s.linked("fit-" + arm, pin)
    if r["source"] != source or r["arm"] != arm or r["plan"] != asdict(CONFIG[arm]):
        raise ValueError("Mismatched fit")
    p = weights(arm)
    c.check(p, r["weights"])
    return r, b | {str(p): r["weights"]}


def make(arm):
    if arm in HEADS:
        return m.Allocation()
    return {"detector": m.Retina, "pen": m.Pen}[arm]()


def norm(x):
    return x.float() * (1 / 255)


def half(x):
    # Match the per-page cast, scaling and pooling at serving time.
    return F.avg_pool2d(norm(x), 2, 2)


def point_batches(images, g, roles):
    small = torch.cat([half(x) for x in images.split(32)])

    def step(net, ids):
        page, move = t.affine(small.index_select(0, ids), g.index_select(0, ids))
        z = t.lighting(page)
        field = net(z)
        return t.supervise(field, move, roles.index_select(0, ids))

    return step, len(images), {"detail_fields": ["focal", "geometry", "role"]}


def strip_batches(images, rows):
    real, labels = strips.actual(images, rows)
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
            "new_prints": N_PRINT,
            "new_labels": c.digest(c.orjson.dumps(more)),
            "new_pixels": c.digest(fake.tobytes()),
        },
    )


@torch.no_grad()
def proposals(images, detector):
    z = []
    a = []
    for x in images.split(16):
        centres, attr = m.pick(detector(half(x)))
        z.append(centres)
        a.append(attr)
    return torch.cat(z), torch.cat(a)


def neighbours(x, g, attr):
    """New views force the allocator to inspect local strokes alongside the detector votes."""
    device = x.device
    d = torch.rand((len(x), 1, 6), device=device) - 0.5
    noise = torch.rand(g.shape, device=device) - 0.5
    cx, cy, w, h, a = g.unbind(-1)
    moved = torch.stack(
        (
            cx + 0.052 * d[..., 0],
            cy + 0.27 * h * noise[..., 1],
            w * (1 + 0.21 * d[..., 1]),
            h * (1 + 0.25 * d[..., 2]),
            a + 0.021 * noise[..., 4],
        ),
        dim=-1,
    )
    crop = m.sample(norm(x), m.window(moved, band=True))
    observed = t.lighting(crop, flat=0.037)
    # A single page can lose the entire role channel. Never expose a gold role.
    flag = (d[..., 3:4] > 0.055).float()
    soft = attr[..., 1:] * flag + (1 - flag) / (m.D + 1)
    return observed, moved, torch.cat([attr[..., :1], soft], -1)


def role_batches(images, g, labels, arm, detector):
    p, att = proposals(images, detector)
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
        task = occupancy.loss(choice, correct, joint=arm == "joint").mean() / m.D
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


def prepare(arm, images, rows):
    if arm == "pen":
        return strip_batches(images, rows)
    g, labels = t.index(rows, images.device)
    if arm == "detector":
        return point_batches(images, g, labels)
    detector = m.Retina()
    detector.load_state_dict(load_file(weights("detector")))
    detector.eval().to(images.device, memory_format=torch.channels_last)
    return role_batches(images, g, labels, arm, detector)


def shadow(net):
    # Batch-normalization moment buffers follow the same moving average as weights.
    material = net.state_dict()
    live = [v for v in material.values() if v.is_floating_point()]
    values = [v.clone() for v in live]

    @torch.no_grad()
    def update(step):
        torch._foreach_lerp_(values, live, max(1.0 - ROLL, 1.0 / (step + 1)))

    def finish():
        seq = iter(values)
        return {
            k: (next(seq) if v.is_floating_point() else v).cpu().contiguous()
            for k, v in material.items()
        }

    return update, finish


def learn(arm, net, job, step, size, properties, plan, matched=None):
    raw = plan_indices(arm, plan, size, s.SEED)
    batches = torch.as_tensor(raw, device=job.device)
    check = dict(
        plan=asdict(plan),
        init=t.fingerprint(net),
        draws=c.digest(raw.tobytes()),
        inputs=properties,
    )
    if matched is not None:
        for k, v in check.items():
            if v != matched[k]:
                raise ValueError("Head comparison differs in " + k)
    count = sum(w.numel() for w in net.parameters())
    print("learn", arm, count, properties, flush=True)
    update, finish = shadow(net)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=plan.peak,
        weight_decay=0.02,
        betas=(0.9, 0.98),
        fused=job.device.type == "cuda",
    )
    torch.manual_seed(s.SEED + 1)
    hist = []
    first = 0
    fields = ["objective", "gradient_norm", *properties["detail_fields"]]
    totals = torch.zeros(len(fields), device=job.device)
    started = perf_counter()
    for j, ids in enumerate(batches.unbind()):
        lr = rate(plan, j)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=job.device.type,
            dtype=torch.bfloat16,
            enabled=job.device.type == "cuda",
        ):
            score, components = step(net, ids)
        score.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        optimizer.step()
        update(j)
        measurement = torch.cat(
            [score.detach()[None], grad.detach()[None], components.detach()]
        )
        totals += measurement
        if j == 0 or (j + 1) % 200 == 0 or j + 1 == plan.n:
            values = (totals / (j + 1 - first)).tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError((j, values))
            hist.append(
                dict(
                    first=first + 1,
                    last=j + 1,
                    lr=lr,
                    elapsed_s=perf_counter() - started,
                    means=dict(zip(fields, values, strict=True)),
                )
            )
            print(
                arm,
                j + 1,
                *[round(v, 6) for v in values],
                round(hist[-1]["elapsed_s"], 2),
                flush=True,
            )
            totals.zero_()
            first = j + 1
    state = finish()
    if not all(torch.isfinite(z).all().item() for z in state.values()):
        raise FloatingPointError("Non-finite terminal state")
    out = save(state)
    return out, dict(
        **check,
        history=hist,
        parameters=count,
        steps=plan.n,
        images=plan.batch * plan.n,
        precision="BF16 autocast, FP32 weights",
        optimize_s=hist[-1]["elapsed_s"],
    )


def train(arm, pin, job, reference):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    cv2.setNumThreads(1)
    images, rows, b = t.data(pin, job.device)
    routine, size, meta = prepare(arm, images, rows)
    torch.manual_seed(s.SEED)
    net = make(arm).train().to(job.device, memory_format=torch.channels_last)
    payload, record = learn(arm, net, job, routine, size, meta, CONFIG[arm], reference)
    return payload, record, b


def main(arm, pin, schedule, detector=None, independent=None):
    stage = "fit-" + arm
    start, b = s.begin(stage, True)
    if weights(arm).exists():
        raise FileExistsError(str(weights(arm)))
    if (detector is not None) != (arm in HEADS) or (independent is not None) != (
        arm == "joint"
    ):
        raise ValueError("Incorrect model pins")
    ref = None
    if detector:
        _, entries = checked("detector", detector, pin)
        b.update(entries)
    if independent:
        ref, entries = checked("independent", independent, pin)
        b.update(entries)
    b.update(
        c.pins(
            [
                s.R / "teach.py",
                s.R / "strips.py",
                c.M / "amount_lens.py",
                c.M / "occupancy.py",
                "research/stream_runtime.py",
                "research/follow_ink/machine.py",
            ]
        )
    )
    b[str(s.A / "training.md")] = schedule
    if arm == "pen":
        b.update(c.pins(strips.TYPES))
    c.verify(b)
    with stream_runtime.job(0.94) as job:
        assert job.gpus == (0,)
        energy = machine.sample(0)
        out, metrics, more = train(arm, pin, job, ref)
        torch.cuda.synchronize()
        final = machine.sample(0)
        gpu = job.usage()
    checks = b | more
    c.verify(checks)
    filename = weights(arm)
    wh = c.install(filename, lambda f: f.write(out))
    assert wh == sha256(out).hexdigest()
    filename.chmod(0o644)
    s.finish(
        stage,
        start,
        checks,
        arm=arm,
        source=pin,
        schedule=schedule,
        weights=wh,
        bytes=len(out),
        gpu=gpu,
        energy=[energy, final],
        board_j=machine.consumed(energy, final),
        seed=s.SEED,
        torch_version=str(torch.__version__),
        **metrics,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
