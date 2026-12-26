"""Fit the shared address map using only the two visual questions per page."""

from hashlib import sha256
from math import cos, pi
import os
import sys

import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F

from equisymbol.visual_dialogue import page_search as p
from research.reading_field import study as device
from research.visual_dialogue import common as c, learn
from . import features, study as s

PASSES = 6
BATCH = 16
SEED = 1200781


def batches(records):
    rng = np.random.default_rng(SEED)
    groups = [
        [i for i, r in enumerate(records) if r["library"] == k] for k in s.FAMILIES
    ]
    assert all(len(g) >= BATCH for g in groups)
    for _ in range(PASSES):
        blocks = []
        for ids in groups:
            order = rng.permutation(ids).tolist()
            v = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
            if len(v[-1]) == 1:
                v[-2].extend(v.pop())
            blocks.extend(v)
        rng.shuffle(blocks)
        assert sorted(i for b in blocks for i in b) == list(range(len(records)))
        yield from blocks


@torch.no_grad()
def moments(records, read, gpu):
    total = 0
    sums, ss = (torch.zeros(p.DIM, device=gpu, dtype=torch.float64) for _ in range(2))
    for i in range(0, len(records), 32):
        x = (
            torch.cat([read(j) for j in range(i, min(i + 32, len(records)))])
            .to(gpu)
            .double()
        )
        total += len(x)
        sums += x.sum(0)
        ss += x.square().sum(0)
    mu = sums / total
    std = (ss / total - mu.square()).clamp_min(0).sqrt()
    return mu.float().cpu(), std.clamp_min(0.0001).float().cpu(), total


def gather(ids, records, read, gpu):
    pages, asks = [], []
    for k in ids:
        x, y, z = read(k).split(records[k]["sizes"])
        pages.append(x)
        asks.extend([y, z])
    features = torch.cat(pages + asks).to(gpu)
    return features, [len(q) for q in pages], [len(q) for q in asks]


def unit(group):
    mode = F.one_hot(group.argmax(-1), num_classes=p.N).to(group.dtype)
    return mode + (group - group.detach())


def objective(law, doc, ask, *, hard=True, reference=False):
    """One retrieval problem per question. Grouping never looks at the answer."""
    if (
        len(ask) != 2 * len(doc)
        or not min(*doc, *ask) > 0
        or sum(doc) + sum(ask) != len(law)
    ):
        raise ValueError("Ragged address mismatch")
    y, x = law.split((sum(doc), sum(ask)))
    if hard:
        y = unit(y)
    x, y = x.flatten(1), y.flatten(1)
    if reference:
        # Different matrix sizes and reductions, useful for the derivative check.
        score = torch.stack(
            [
                torch.stack(
                    [(q @ page.T).max(1).values.mean() for page in y.split(doc)]
                )
                for q in x.split(ask)
            ]
        )
    else:
        raw = x @ y.T
        high = torch.stack([v.max(1).values for v in raw.split(doc, dim=1)], dim=1)
        score = torch.stack([z.mean(0) for z in high.split(ask)])
    target = torch.arange(len(doc), device=law.device).repeat_interleave(2)
    return F.cross_entropy(score * (80.0 / p.GROUPS), target), score, target


def optimizer(net):
    return torch.optim.AdamW(
        [net.W],
        lr=0.025,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )


def rate(step, count):
    if step < 32:
        return 0.025 * (step + 1) / 32
    return 0.025 * (0.55 + 0.45 * cos(pi * (step + 1 - 32) / (count - 32)))


def update(net, opt, group, i, count):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = rate(i, count)
    x, d, a = group
    loss, score, target = objective(net(x), d, a)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return (float(loss.detach()), int((score.argmax(1) == target).sum()), float(norm))


def check(net, group, n):
    x, d, a = group
    law = net(x).detach()
    ds, qs = d[:2], a[:4]
    probe = (
        torch.cat([law[: sum(ds)], law[sum(d) : sum(d) + sum(qs)]])
        .double()
        .requires_grad_()
    )

    def dense(alt):
        y, _, _ = objective(probe, ds, qs, hard=False, reference=alt)
        return y.detach(), torch.autograd.grad(y, probe)[0]

    y, g = dense(False)
    z, h = dense(True)
    torch.testing.assert_close(y, z, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(g, h, rtol=1e-8, atol=1e-9)
    # First two pages, each query checked against all patches.
    x0 = probe.detach().float()
    docs = x0[: sum(ds)]
    query = x0[sum(ds) :]
    known = p.pack(docs.argmax(-1))
    addr = unit(docs)
    simple = (query.flatten(1) @ addr.flatten(1).T) / p.GROUPS
    look = p.lookup(query, known)
    error = (simple - look / p.SCALE).abs().max().item()
    assert error < 1.0e-6 and torch.equal(p.unpack(known), docs.argmax(-1))
    origin = {k: v.clone() for k, v in net.state_dict().items()}
    init = learn.digest(origin)
    step = update(net, optimizer(net), group, 0, n)
    first = learn.digest(net.state_dict())
    net.load_state_dict(origin)
    net.zero_grad(set_to_none=True)
    assert first != init == learn.digest(net.state_dict())
    return dict(
        initial=init,
        first=first,
        update=step,
        lookup_error=error,
        max_gradient_error=(g - h).abs().max().item(),
        dense_error=abs(float(y - z)),
        pairs=len(d),
        positions=len(x),
        patches_checked=look.numel(),
    )


def main(pin):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    t = s.begin("fit", True)
    assert not s.WEIGHTS.exists()
    source = s.read("features", pin)
    bindings = source["bindings"] | s.bind(
        s.path("features"), s.R / "fit.py", c.R / "learn.py"
    )
    gpu = {}
    counts = []
    torch.use_deterministic_algorithms(True)
    with features.reader(source, "fit") as (records, read), device.device(gpu) as dev:
        mean, std, total = moments(records, read, dev)
        net = p.Alphabet(mean, std).to(dev)
        flow = list(batches(records))
        steps = len(flow)
        assert steps == PASSES * 352
        pre = check(net, gather(flow[0], records, read, dev), steps)
        print("checked", pre, flush=True)
        opt = optimizer(net)
        curve = []
        for i, ids in enumerate(flow):
            group = gather(ids, records, read, dev)
            loss, correct, norm = update(net, opt, group, i, steps)
            if not i:
                assert learn.digest(net.state_dict()) == pre["first"]
            curve.append(
                dict(
                    step=i + 1,
                    loss=loss,
                    positions=len(group[0]),
                    correct=correct,
                    grad=norm,
                    rate=rate(i, steps),
                    queries=2 * len(ids),
                )
            )
            if (i + 1) % (steps // PASSES) == 0:
                epoch = curve[-(steps // PASSES) :]
                assert sum(x["positions"] for x in epoch) == total
                counts.append(
                    dict(
                        examples=sum(x["queries"] for x in epoch),
                        correct=sum(x["correct"] for x in epoch),
                        loss=sum(x["loss"] for x in epoch) / len(epoch),
                    )
                )
                print("epoch", len(counts), counts[-1], flush=True)
        binary = save({k: v.cpu().contiguous() for k, v in net.state_dict().items()})
        final = learn.digest(net.state_dict())
        fresh = p.Alphabet.restore(binary, dev)
        assert learn.digest(fresh.state_dict()) == final
        probe = gather(flow[0], records, read, dev)[0]
        assert torch.equal(fresh.encode(probe), net.encode(probe))
    weights = c.install(s.WEIGHTS, lambda sink: sink.write(binary))
    assert weights == sha256(binary).hexdigest()
    s.publish(
        "fit",
        t,
        bindings,
        features=pin,
        checks=pre,
        weights=weights,
        schedule=c.digest(c.orjson.dumps(flow)),
        steps=steps,
        training=counts,
        batches=curve,
        terminal=final,
        bytes=len(binary),
        trainable=net.W.numel(),
        moments=2 * p.DIM,
        frozen=source["gpu"]["parameters"],
        patches=total,
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
