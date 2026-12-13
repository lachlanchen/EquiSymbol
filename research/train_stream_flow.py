"""Train the terminal three-way reader on wrapped training documents, on one CPU."""

from __future__ import annotations
from hashlib import sha256
from math import cos, pi
from time import perf_counter
import sys

import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F

from radial.stream_flow import Model, FEATURES, HOME
from research import stream_flow_material as base
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

HERE = "research/train_stream_flow.py"
FIT = base.PUBLIC / "fit.json"
WEIGHT = HOME / "boundary.safetensors"
TRAIN = ("prepared.jsonl.gz", "fit.f16", "labels.u8")
EPOCHS = 16
MINI = 2048
SEED = 1275901


def load(stamp):
    report = base.verified(stamp, only=TRAIN)
    if not report["eligible"]:
        raise ValueError("Check the enrolled sample")
    items = list(load_rows(base.SOURCE / TRAIN[0], report["files"][TRAIN[0]]))
    labels = np.fromfile(base.SOURCE / TRAIN[2], dtype="u1")
    assert labels.size == report["training"]["gaps"]
    fit = np.empty_like(labels, dtype=bool)
    cursor = 0
    for item in items:
        assert item["offset"] == cursor and item["n"] > 0
        fit[cursor : cursor + item["n"]] = not item["validation"]
        cursor += item["n"]
    assert cursor == len(fit)
    for counts, mask in zip(report["training"]["labels"], [fit, ~fit], strict=True):
        assert list(np.bincount(labels[mask], minlength=3)) == counts
    fields = np.fromfile(base.SOURCE / TRAIN[1], dtype="<f2").reshape(len(labels), FEATURES)
    assert np.isfinite(fields).all()
    assert labels.min() == 0 and labels.max() == 2
    train, dev = (torch.tensor(np.flatnonzero(v)) for v in (fit, ~fit))
    return torch.from_numpy(fields), torch.from_numpy(labels).long(), train, dev


@torch.inference_mode()
def metric(net, fields, y, idx):
    gold = y[idx]
    logits = torch.cat([net(fields[v]) for v in idx.split(8192)])
    matrix = torch.bincount(3 * gold + logits.argmax(1), minlength=9).reshape(3, 3)
    return dict(
        confusion=matrix.tolist(),
        n=len(idx),
        exact=int(matrix.diagonal().sum()),
        loss=F.cross_entropy(logits, gold).item(),
    )


def schedule(step, total):
    return 0.0002 + 0.5 * 0.0038 * (1 + cos(pi * step / max(1, total - 1)))


def train(stamp):
    begin = perf_counter()
    group = cpu()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    if not __debug__ or FIT.exists() or WEIGHT.exists():
        raise ValueError("Keep the original fit")
    x, y, train, dev = load(stamp)
    tick = perf_counter()
    net = Model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01, foreach=False)
    total = EPOCHS * ((len(train) + MINI - 1) // MINI)
    curve = []
    steps = 0
    digest = sha256()
    for e in range(EPOCHS):
        order = train[torch.randperm(len(train))]
        digest.update(order.numpy().astype("<u4").tobytes())
        loss = 0.0
        for j in order.split(MINI):
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = schedule(steps, total)
            value = F.cross_entropy(net(x[j]), y[j])
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            loss += value.item() * len(j)
        curve.append(
            dict(epoch=e + 1, training=loss / len(order), intervals=steps, elapsed=perf_counter() - tick)
        )
        print(e + 1, steps, loss / len(order), round(perf_counter() - tick, 2), flush=True)
    elapsed = perf_counter() - tick
    assert steps == total
    net.eval()
    val = metric(net, x, y, dev)
    buf = save(net.state_dict())
    pin = sha256(buf).hexdigest()
    WEIGHT.parent.mkdir(exist_ok=True, parents=True)
    with WEIGHT.open("xb") as dest:
        dest.write(buf)
    reloaded = Model.load(pin)
    assert val == metric(reloaded, x, y, dev)
    params = sum(t.numel() for t in net.parameters())
    assert sha(base.RECEIPT) == stamp
    result = dict(
        source=stamp,
        model=str(WEIGHT),
        weights=pin,
        bytes=len(buf),
        parameters=params,
        script=sha(HERE),
        training=dict(
            seed=SEED,
            steps=total,
            epochs=EPOCHS,
            examples=len(train),
            batch=MINI,
            iterations=len(train) * EPOCHS,
            order=digest.hexdigest(),
            elapsed=elapsed,
            curve=curve,
        ),
        validation=val,
        cost=receipt(group, begin),
    )
    write(FIT, result)
    print(sha(FIT), params, val, flush=True)


def authenticate(pin):
    if not __debug__ or not pin or sha(FIT) != pin:
        raise ValueError("Supply the terminal fit")
    record = read(FIT)
    assert (
        record["model"] == str(WEIGHT)
        and record["weights"] == sha(WEIGHT)
        and record["script"] == sha(HERE)
    )
    return record


if __name__ == "__main__":
    train(*sys.argv[1:])
