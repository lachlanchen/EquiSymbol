"""Train one two-stage selector on all registered examples, preserving the terminal weights."""

from math import ceil
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save
import torch
from torch.nn.functional import cross_entropy
from equisymbol.reading_tables import selector, pattern
from research.train_stream_corpus import energy
from research.one_field.metrics import energy as delta
from . import study as s
from .study import c
from .lessons import PLAN, SEED

BATCH = 128
EPOCHS = 12


def objective(net, data, sample):
    where = net.locate(data["values"][sample], data["exists"][sample])
    what = net.lookup(
        data["query"][sample],
        data["titles"][sample],
        data["measures"][sample],
        data["mask"][sample],
    )
    key = data["key"][sample]
    col = data["column"][sample]
    valid = col >= 0
    row_loss = cross_entropy(where, key)
    col_loss = cross_entropy(
        what, col, ignore_index=-100, reduction="sum"
    ) / valid.sum().clamp_min(1)
    loss = row_loss + col_loss
    with torch.no_grad():
        k = key == where.argmax(-1)
        correct = col == what.argmax(-1)
        results = torch.stack(
            (
                row_loss * key.numel(),
                col_loss * valid.sum(),
                k.sum(),
                correct.sum(),
                (k & (correct | ~valid)).sum(),
                valid.sum(),
                (k & ~valid).sum(),
            )
        )
    return loss, results


def train(net, data):
    n = len(data["key"])
    steps = ceil(n / BATCH) * EPOCHS
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=0.0003
    )
    epochs = []
    net.train()
    for i in range(EPOCHS):
        block = torch.zeros(7, device="cuda", dtype=torch.float64)
        start = perf_counter()
        for indexes in torch.randperm(n, device="cuda").split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss, out = objective(net, data, indexes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            block.add_(out.double())
        a, d, k, r, j, v, negative = block.tolist()
        record = dict(
            epoch=i + 1,
            examples=n,
            anchors=int(k),
            fields=int(r),
            joint=int(j),
            refusals=int(negative),
            positive=int(v),
            total=a / n + d / v,
            lr=schedule.get_last_lr()[0],
            wall_s=perf_counter() - start,
        )
        print(record, flush=True)
        epochs.append(record)
    assert steps == schedule.last_epoch
    return epochs, steps


def main(pin):
    t, b, parent = s.begin(
        "fit",
        [
            s.R / "fit.py",
            s.R / "measures.py",
            s.R / "lessons.py",
            s.E / "pattern.py",
            s.E / "selector.py",
            "research/train_stream_corpus.py",
            "research/one_field/metrics.py",
            c.check(s.A / "learning.md", PLAN),
            "tests/test_reading_tables.py",
            s.path("lock"),
        ],
        "measures",
        pin,
    )
    locked = s.read("lock", b[str(s.path("lock"))])
    assert locked["lessons"] == parent["lessons"]
    assert torch.cuda.device_count() == 1 and not (s.WEIGHTS / "model.json").exists()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    board = energy([0])
    torch.cuda.set_per_process_memory_fraction(
        (19 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    net = selector.Selector()
    initial = c.digest(save(net.state_dict()))
    net.cuda()
    with np.load(s.W / "measures.npz", allow_pickle=False) as z:
        data = {k: torch.from_numpy(z[k]).cuda() for k in z.files}
    assert len(data["key"]) == parent["examples"]
    torch.cuda.synchronize()
    t0 = perf_counter()
    epochs, updates = train(net, data)
    torch.cuda.synchronize()
    duration = perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    end = energy([0])
    assert peak <= 19 << 30
    net.cpu().eval()
    weights = c.install(
        s.WEIGHTS / "selector.safetensors", lambda f: f.write(save(net.state_dict()))
    )
    info = dict(
        parameters=sum(p.numel() for p in net.parameters()),
        weights=weights,
        training=pin,
        initial=initial,
        plan=PLAN,
        seed=SEED,
        rows=parent["examples"],
        steps=updates,
        hidden=selector.WIDTH,
        bins=pattern.BINS,
    )
    meta = c.save(s.WEIGHTS / "model.json", info)
    restored = selector.Binding.load(expected=meta)
    assert all(
        torch.equal(v, restored.net.state_dict()[k])
        for k, v in net.state_dict().items()
    )
    with torch.inference_mode():
        q = {k: v[:BATCH].cpu() for k, v in data.items()}
        pairs = [objective(m, q, slice(None)) for m in (net, restored.net)]
        assert all(torch.equal(x, y) for x, y in zip(*pairs, strict=True))
    b.update(c.pins([s.WEIGHTS / "model.json", s.WEIGHTS / "selector.safetensors"]))
    s.finish(
        "fit",
        t,
        b,
        {},
        measures=pin,
        model=meta,
        information=info,
        epochs=epochs,
        updates=updates,
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        board=delta(board, end),
        before=board,
        after=end,
        fit_s=duration,
        peak=peak,
        reload=BATCH,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
