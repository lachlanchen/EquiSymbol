"""Fit the probability of keeping the proposed answer on an unfamiliar page."""

import hashlib
import math
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load, save
import torch

from equisymbol import cross_page as net
from . import study as s, fit_data as f
from .study import c


RATE = 0.001
EPOCHS = 6
BATCH = 256
STATE = "judge.safetensors"


def split(lessons):
    # Repeated visual questions must remain together.
    held = np.fromiter(
        (
            int.from_bytes(
                hashlib.sha256(b"cross-page/train/" + q.tobytes()).digest()[:8], "big"
            )
            % 10
            == 0
            for q in lessons["q"]
        ),
        dtype=bool,
        count=len(lessons),
    )
    return np.where(~held)[0], np.where(held)[0]


def threshold(values, hits, min_count=30):
    """Maximize the number of accepted calls at precision >= 1/2. Keep ties together."""
    assert len(values) == len(hits) and np.isfinite(values).all()
    order = np.argsort(-values, kind="stable")
    ranks = values[order]
    at_end = np.r_[ranks[1:] != ranks[:-1], True]
    n = np.arange(1, len(values) + 1)
    correct = hits[order].astype(int).cumsum()
    eligible = (n >= min_count) & (2 * correct >= n) & at_end
    chosen = int(np.max(n[eligible], initial=0))
    return dict(
        total=len(n),
        correct=int(correct[-1]),
        selected=chosen,
        level=float(ranks[chosen - 1]) if chosen else None,
        hits=int(correct[chosen - 1]) if chosen else 0,
    )


def lr(i, total):
    portion = (i + 1) / total
    if portion < 0.05:
        return RATE * portion / 0.05
    return RATE * (
        0.05 + 0.95 * (1 + math.cos(math.pi * (portion - 0.05) / 0.95)) * 0.5
    )


def memory(d):
    n = d["groups"]
    buf = np.memmap(s.file(d, "training.bin"), mode="r", dtype=f.TABLE, shape=(n,))
    x = torch.empty(n, f.SLOTS, f.SIZE, dtype=torch.float16, device="cuda")
    y = torch.empty(n, f.SLOTS, 3, dtype=torch.float32, device="cuda")
    valid = torch.empty(n, f.SLOTS, dtype=torch.bool, device="cuda")
    for start in range(0, n, 1024):
        region = slice(start, start + 1024)
        x[region].copy_(torch.from_numpy(buf["data"][region].copy()))
        y[region].copy_(torch.from_numpy(buf["labels"][region].copy()))
        valid[region].copy_(torch.from_numpy(buf["stop"][region] > 0))
    assert valid.any(1).all() and valid.sum() == d["counts"]["windows"]
    assert (
        y[:, :, 0].sum() == d["correct_windows"]
        and y[:, :, 0].amax(1).sum() == d["correct_groups"]
    )
    return x, y, valid


@torch.no_grad()
def center(model, train, x, valid):
    sums = torch.zeros(f.SIZE, dtype=torch.float64, device=x.device)
    ss = sums.clone()
    count = 0
    for k in range(0, len(train), 512):
        ids = torch.from_numpy(train[k : k + 512]).to(x.device)
        values = x.index_select(0, ids).flatten(0, 1).float()
        mask = valid.index_select(0, ids).flatten()
        # Padded vectors are entirely zero.
        sums += values.sum(0, dtype=torch.float64)
        ss += values.square().sum(0, dtype=torch.float64)
        count += mask.sum()
    mean = sums / count
    model.offset.copy_(mean)
    model.scale.copy_((ss / count - mean.square()).clamp_min(0.0001).sqrt())
    return int(count)


@torch.inference_mode()
def hold(net, which, x, y, valid):
    net.eval()
    out = []
    for k in range(0, len(which), 512):
        ids = torch.from_numpy(which[k : k + 512]).to(x.device)
        logits = net(x.index_select(0, ids))[..., 0]
        scores, index = logits.masked_fill(~valid.index_select(0, ids), -torch.inf).max(
            -1
        )
        labels = y.index_select(0, ids)[..., 0].gather(1, index[:, None]).squeeze(1)
        out.append(torch.stack((scores, labels, index.float()), dim=1))
    return torch.cat(out).cpu().numpy()


def run(d):
    start = perf_counter()
    _, lessons, _ = s.lessons()
    train, validation = split(lessons)
    assert len(train) + len(validation) == len(lessons) and len(validation) > 1000
    x, y, valid = memory(d)
    torch.manual_seed(s.SEED)
    model = net.Judge().to(x.device)
    size = sum(p.numel() for p in model.parameters())
    assert size < 2_000_000
    windows = center(model, train, x, valid)
    valid_cost = int(valid.sum()) - windows
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=RATE, weight_decay=0.01, fused=True
    )
    batches = (len(train) + BATCH - 1) // BATCH
    steps = EPOCHS * batches
    chart = []
    exposure = hashlib.sha256()
    total = 0
    model.train()
    torch.cuda.synchronize()
    epoch0 = perf_counter()
    for epoch in range(EPOCHS):
        order = np.random.default_rng(s.SEED + epoch).permutation(train)
        assert np.array_equal(np.sort(order), train)
        exposure.update(order.astype("<i8").tobytes())
        values = torch.zeros(4, device=x.device, dtype=torch.float64)
        for j in range(0, len(train), BATCH):
            optimizer.param_groups[0]["lr"] = lr(total, steps)
            ids = torch.from_numpy(order[j : j + BATCH]).to(x.device)
            pred = model(x.index_select(0, ids))
            cost, bce, comp = net.loss(
                pred, y.index_select(0, ids), valid.index_select(0, ids)
            )
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            values += torch.stack([cost, bce, comp, norm]).detach()
            total += 1
        report = (values / batches).tolist()
        assert np.isfinite(report).all()
        chart.append(
            dict(
                epoch=epoch + 1,
                batches=batches,
                loss=report[0],
                per_window=report[1],
                group=report[2],
                norm=report[3],
                seconds=perf_counter() - epoch0,
            )
        )
        print(chart[-1], flush=True)
    torch.cuda.synchronize()
    finished = perf_counter()
    assert total == steps
    validation_calls = hold(model, validation, x, y, valid)
    rule = threshold(validation_calls[:, 0], validation_calls[:, 1])
    frozen = save(
        {
            k: v.detach().cpu().contiguous()
            for k, v in sorted(model.state_dict().items())
        }
    )
    files = {STATE: c.install(s.W / STATE, lambda fd: fd.write(frozen))}
    other = net.Judge().install(load((s.W / STATE).read_bytes())).to(x.device)
    repeat = hold(other, validation, x, y, valid)
    assert np.array_equal(repeat, validation_calls)
    files["tuning.npy"] = c.install(
        s.W / "tuning.npy", lambda fd: np.save(fd, repeat, allow_pickle=False)
    )
    return dict(
        rate=RATE,
        epochs=EPOCHS,
        batch_size=BATCH,
        seed=s.SEED,
        steps=steps,
        history=chart,
        files=files,
        calibration=rule,
        restored=True,
        train=len(train),
        train_pages=windows,
        holdout=len(validation),
        held_pages=valid_cost,
        seconds=finished - epoch0,
        prepare=epoch0 - start,
        size=len(frozen),
        parameters=size,
        reader=d["reader"],
        extra_state=2 * f.SIZE,
        exposure=exposure.hexdigest(),
        train_order=c.digest(train.astype("<i8").tobytes()),
        held_order=c.digest(validation.astype("<i8").tobytes()),
    )


def main(pin):
    t, b = s.begin("fit", s.path("features"), s.R / "fit.py", *f.SHARED, gpu=True)
    record = s.read("features", pin)
    s.read("reserve", record["reserve"])
    first = f.start()
    info = run(record)
    board = f.stop(first)
    s.publish("fit", t, b, features=pin, reserve=record["reserve"], board=board, **info)


if __name__ == "__main__":
    main(*sys.argv[1:])
