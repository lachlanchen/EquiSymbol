"""Fit visual source logits in the exact order of the original binary comparison."""

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save
import torch

from equisymbol.question_policy import QuestionPolicy
from equisymbol.question_evidence import Sources
from research.reading_prior import calibrate
from research.conditional_reading import fit as course
from . import study as s
from .study import c

WEIGHTS = "policy.safetensors"
LOG = "updates.npy"


def restore(doc):
    net = Sources().requires_grad_(False).eval()
    net.load_state_dict(load_file(str(s.file(doc, WEIGHTS))), strict=True)
    return net


def labels(data):
    bins = calibrate.cuts()
    group = np.repeat(np.arange(4), [n for k, n in bins])
    assert np.array_equal(data.index[:, 4], group == 0)
    mask = data.index[:, 5] == 0
    n = np.bincount(group[mask]).tolist()
    assert sum(n) == 256493 and len(mask) - sum(n) == 13490
    return torch.as_tensor(group, device=data.device), dict(
        zip((k for k, _ in bins), n, strict=True)
    )


@torch.inference_mode()
def inspect_check(net, data, y):
    by_source = torch.zeros(16, device=data.device, dtype=torch.long)
    by_reader = torch.zeros(4, device=data.device, dtype=torch.long)
    for ix in course.schedule(data.index, s.SEED, True):
        p, q, t = data.take(ix)
        z = net(p, q)
        groups = y[torch.as_tensor(ix, device=data.device)]
        assert torch.isfinite(z).all() and torch.equal(groups == 0, t.bool())
        by_source.scatter_add_(0, 4 * groups + z.argmax(1), torch.ones_like(t))
        predicted = (z[:, 0] > z[:, 1:].logsumexp(1)).long()
        by_reader.scatter_add_(0, 2 * t + predicted, torch.ones_like(t))
    assert int(by_reader.sum()) == int(by_source.sum()) == 13490
    return dict(
        group=by_source.reshape(4, 4).cpu().tolist(),
        task=by_reader.reshape(2, 2).cpu().tolist(),
    )


def main(plan):
    assert plan == s.PLAN
    now, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.old.R / "fit.py",
        s.old.R / "project.py",
        s.old.path("project"),
        s.prior.R / "calibrate.py",
        calibrate.windows.path("course"),
        gpu=True,
    )
    data = course.Lesson(s.old.read("project", s.PROJECT), "cuda")
    spec = s.old.read("fit", s.TRAIN)
    y, training = labels(data)
    previous = s.binary.read("fit", s.prior.TRAIN)
    board = s.energy.energy()
    torch.manual_seed(spec["seed"])
    assert spec["seed"] == s.SEED
    epochs = []
    steps = spec["steps"]
    log = torch.empty((steps, 4), device="cuda")
    i = 0
    net = Sources().train().cuda()
    parameters = sum(x.numel() for x in net.parameters())
    assert parameters == previous["parameters"] + 3 * 129 == 530340
    torch.manual_seed(s.SEED)
    other = QuestionPolicy()
    assert all(
        torch.equal(t.cpu(), other.state_dict()[k])
        for k, t in net.state_dict().items()
        if not k.startswith("select.4.")
    )
    assert len(net.select) == 5
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    tic = perf_counter()
    for e, ref in enumerate(spec["epochs"]):
        offset = i
        batches = course.schedule(data.index, s.SEED + e)
        order = np.concatenate(batches).astype("<u4")
        key = sha256(order.tobytes()).hexdigest()
        assert key == previous["epochs"][e]["order"]
        assert key == ref["order"] and len(order) == ref["visits"]
        for ix in batches:
            opt.param_groups[0]["lr"] = course.rate(i, steps)
            p, q, target = data.take(ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = net(p, q)
            weight = data.balance[target]
            group = y[torch.as_tensor(ix, device="cuda")]
            loss = torch.nn.functional.cross_entropy(score, group, reduction="none")
            risk = (weight * loss).mean()
            risk.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            log[i, 0] = risk.detach() * len(ix)
            log[i, 1] = (score.detach().argmax(1) == group).sum()
            log[i, 2] = norm
            log[i, 3] = weight.sum()
            i += 1
            if i % 256 == 0:
                assert torch.isfinite(log[i - 1]).all()
        batch = log[offset:i].cpu().numpy().astype(np.float64)
        assert np.isfinite(batch).all() and abs(batch[:, 3].sum() - len(order)) < 1
        epochs.append(
            dict(
                visits=len(order),
                order=key,
                updates=i - offset,
                loss=float(batch[:, 0].sum() / len(order)),
                accuracy=float(batch[:, 1].sum() / len(order)),
                peak=float(batch[:, 2].max()),
            )
        )
        print(e + 1, i, epochs[-1], flush=True)
    seconds = perf_counter() - tic
    assert i == steps == 16158 and len(epochs) == course.EPOCHS == 6
    net.eval().requires_grad_(False)
    table = inspect_check(net, data, y)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    summary = log.cpu().numpy()
    files = {
        WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(save(state))),
        LOG: c.install(s.W / LOG, lambda f: np.save(f, summary, allow_pickle=False)),
    }
    clone = restore(dict(files=files))
    assert all(torch.equal(v, clone.state_dict()[k]) for k, v in state.items())
    page, query, _ = data.take(batches[-1])
    restored = clone.cuda()
    a = net(page, query)
    assert torch.equal(a, restored(page, query)) and torch.equal(
        a, net(page[:, :1], query)
    )
    s.finish(
        "fit",
        now,
        b,
        files=files,
        board=board,
        original=s.TRAIN,
        epochs=epochs,
        steps=i,
        parameters=parameters,
        training=training,
        binary=s.prior.TRAIN,
        seconds=seconds,
        matrix=table,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
