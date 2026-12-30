"""Run the matched course with a page-invariant reading policy."""

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save
import torch

from equisymbol.question_policy import QuestionPolicy
from research.conditional_reading import fit as course
from . import study as s
from .study import c

WEIGHTS = "policy.safetensors"
LOG = "updates.npy"


def restore(doc):
    net = QuestionPolicy().requires_grad_(False).eval()
    net.load_state_dict(load_file(str(s.file(doc, WEIGHTS))), strict=True)
    return net


def main(plan):
    assert plan == s.PLAN
    now, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.old.R / "fit.py",
        s.old.R / "project.py",
        s.old.path("project"),
        gpu=True,
    )
    data = course.Lesson(s.old.read("project", s.PROJECT), "cuda")
    spec = s.old.read("fit", s.TRAIN)
    board = s.energy.energy()
    torch.manual_seed(spec["seed"])
    assert spec["seed"] == s.SEED
    epochs = []
    steps = spec["steps"]
    log = torch.empty((steps, 4), device="cuda")
    i = 0
    net = QuestionPolicy().train().cuda()
    assert sum(x.numel() for x in net.parameters()) == spec["parameters"]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    tic = perf_counter()
    for e, ref in enumerate(spec["epochs"]):
        offset = i
        batches = course.schedule(data.index, s.SEED + e)
        order = np.concatenate(batches).astype("<u4")
        key = sha256(order.tobytes()).hexdigest()
        assert key == ref["order"] and len(order) == ref["visits"]
        for ix in batches:
            opt.param_groups[0]["lr"] = course.rate(i, steps)
            p, q, target = data.take(ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = net(p, q)
            weight = data.balance[target]
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                score, target.float(), reduction="none"
            )
            risk = (weight * bce).mean()
            risk.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            log[i, 0] = risk.detach() * len(ix)
            log[i, 1] = ((score.detach() > 0) == target.bool()).sum()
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
    table = course.counts(net, data)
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
        parameters=spec["parameters"],
        seconds=seconds,
        matrix=table,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
