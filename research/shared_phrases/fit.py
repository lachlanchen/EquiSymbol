"""Run the matched course with a policy restricted to shared visual runs."""

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save
import torch

from equisymbol.shared_phrases import Policy, matches, PAD
from research.conditional_reading import fit as course
from . import study as s
from .study import c

WEIGHTS = "policy.safetensors"
LOG = "updates.npy"


class TraceLesson(course.Lesson):
    def __init__(self, doc, device):
        super().__init__(doc, device)
        stream = self.values.cpu().numpy()
        mark = np.full((len(self.index), int(self.index[:, 3].max())), PAD, dtype="<i2")
        for i, (p, n, q, m, _, _) in enumerate(self.index):
            p, n, q, m = map(int, (p, n, q, m))
            mark[i, :m] = matches(stream[p : p + n], stream[q : q + m])
        self.digest = sha256(mark.tobytes()).hexdigest()
        self.trace = torch.from_numpy(mark).to(device)

    def take(self, ix):
        width = int(self.index[ix, 3].max())
        order = torch.as_tensor(ix, dtype=torch.long, device=self.device)
        _, _, q, m, label, _ = self.addresses.index_select(0, order).unbind(1)
        step = self.range[:width][None, :]
        valid = step < m[:, None]
        query = (
            self.values[(q[:, None] + step).masked_fill(~valid, 0)]
            .long()
            .masked_fill(~valid, PAD)
        )
        return self.trace.index_select(0, order)[:, :width].long(), query, label


def restore(doc):
    net = Policy().requires_grad_(False).eval()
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
    feature_start = perf_counter()
    data = TraceLesson(s.old.read("project", s.PROJECT), "cuda")
    feature_seconds = perf_counter() - feature_start
    spec = s.old.read("fit", s.TRAIN)
    board = s.energy.energy()
    torch.manual_seed(spec["seed"])
    assert spec["seed"] == s.SEED
    epochs = []
    steps = spec["steps"]
    log = torch.empty((steps, 4), device="cuda")
    i = 0
    net = Policy().train().cuda()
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
    assert torch.equal(a, restored(page, query))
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
        feature_seconds=feature_seconds,
        run_sha256=data.digest,
        matrix=table,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
