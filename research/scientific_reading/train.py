"""One prespecified end-to-end pass over the supervised QASPER training table per epoch."""

import copy
import math
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save, load
from equisymbol.paper_routes import Predictor, average, objective

from . import study as s, prepare
from .study import c

BATCH = 24
EPOCHS = 24
LR = 0.002
SEED = 30270105


def filename(mode):
    if mode not in s.TREATMENTS:
        raise ValueError("Unknown objective")
    return mode + ".safetensors"


class Table:
    def __init__(self, x, device):
        self.counts = x["limits"][:, 1].copy()
        self.n = len(self.counts)
        positions = np.cumsum(self.counts) - self.counts
        self.columns = torch.as_tensor(
            np.column_stack((x["limits"], positions)), device=device
        )
        self.data = {
            k: torch.as_tensor(v, device=device) for k, v in x.items() if k != "limits"
        }
        self.device = device

    def order(self, epoch):
        rng = np.random.Generator(np.random.PCG64(SEED + epoch))
        blocks = []
        sorted_rows = np.argsort(self.counts, kind="stable")
        for start in range(0, self.n, 8 * BATCH):
            p = rng.permutation(sorted_rows[start : start + 8 * BATCH])
            blocks.extend([p[j : j + BATCH] for j in range(0, len(p), BATCH)])
        rng.shuffle(blocks)
        if not np.array_equal(np.sort(np.concatenate(blocks)), np.arange(self.n)):
            raise ArithmeticError
        return blocks

    def take(self, ids):
        d = self.data
        positions = torch.as_tensor(ids, device=self.device)
        fi, lens, qi = self.columns.index_select(0, positions).unbind(1)
        rows = torch.arange(int(self.counts[ids].max()), device=self.device)
        valid = rows[None, :] < lens[:, None]
        # Repeat a legal address in the padding. It carries neither a logit nor mass.
        offset = rows[None, :] * valid
        idx = qi[:, None] + offset
        return (
            d["pair"][idx],
            d["question"].index_select(0, positions),
            d["field"][fi[:, None] + offset],
            valid,
            d["target"][idx] * valid,
            d["other"][idx] * valid,
        )


@torch.inference_mode()
def spread(net, table, teacher):
    if not net.dual:
        return {}
    out = {}
    for kind, model, key in (
        ("questions", net.question, "question"),
        ("regions", net.paper, "field"),
        ("teacher", teacher, "field"),
    ):
        if model is None:
            continue
        x = model(table.data[key])
        value = x.double()
        variance = value.var(0, correction=0)
        sigma = value.mT @ value / len(x)
        dist = torch.linalg.eigvalsh(sigma.cpu()).clamp_min(0)
        e = dist / dist.sum().clamp_min(1.0e-12)
        out[kind] = dict(
            rows=len(x),
            variance=float(variance.sum()),
            centroid=float(value.mean(0).norm()),
            effective_dimension=math.exp(float(-torch.xlogy(e, e).sum())),
            smallest_norm=float(value.norm(dim=-1).min()),
        )
    return out


def schedule(i, n):
    width = max(1, n // 20)
    if i < width:
        return LR * (0.05 + 0.95 * (i + 1) / width)
    return LR * (0.55 + 0.45 * math.cos(math.pi * (i + 1 - width) / max(n - width, 1)))


def fit(table, mode, *, after_fit=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = Predictor(mode != "match").to(table.device)
    initial = c.digest(save(net.state_dict()))
    local = c.digest(save(net.local.state_dict()))
    teacher = None
    if mode in ("predict", "displaced"):
        teacher = copy.deepcopy(net.paper).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=LR,
        weight_decay=0.01,
        betas=(0.9, 0.98),
        eps=1.0e-8,
        fused=table.device == "cuda",
    )
    plan = [table.order(i) for i in range(EPOCHS)]
    total = sum(map(len, plan))
    before = spread(net, table, teacher)
    blocks = sha256()
    step = 0
    curve = []
    sync = torch.cuda.synchronize if table.device == "cuda" else lambda: None
    sync()
    start = perf_counter()
    for epoch, order in enumerate(plan):
        count = 0
        metrics = torch.zeros(4, device=table.device)
        for ids in order:
            opt.param_groups[0]["lr"] = schedule(step, total)
            blocks.update(len(ids).to_bytes(4, "little") + ids.astype("<i4").tobytes())
            batch = table.take(ids)
            opt.zero_grad(set_to_none=True)
            loss, row = objective(
                net,
                *batch[:-1],
                teacher=teacher,
                target=batch[-1] if mode == "displaced" else batch[-2],
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            metrics[:3] += row
            metrics[3] = torch.maximum(norm.detach(), metrics[3])
            opt.step()
            if teacher is not None:
                average(teacher, net.paper)
            step += 1
            count += len(ids)
        assert count == table.n and torch.isfinite(metrics).all()
        values = metrics.cpu().tolist()
        record = dict(
            epoch=epoch + 1,
            n=count,
            loss=values[0] / count,
            alignment=values[1] / count,
            first=values[2] / count,
            max_norm=values[3],
            seconds=perf_counter() - start,
        )
        curve.append(record)
        print(
            epoch + 1,
            round(record["loss"], 5),
            round(record["first"], 4),
            round(record["seconds"], 3),
            flush=True,
        )
    sync()
    wall = perf_counter() - start
    assert (
        step == total
        and wall > 0
        and all(torch.isfinite(v).all() for v in net.parameters())
    )
    if after_fit is not None and teacher is not None:
        after_fit(teacher)
    return net, dict(
        parameters=sum(v.numel() for v in net.parameters()),
        baseline=local,
        initial=initial,
        visits=table.n * EPOCHS,
        epochs=EPOCHS,
        updates=total,
        batch=BATCH,
        order=blocks.hexdigest(),
        start=before,
        finish=spread(net, table, teacher),
        curve=curve,
        training_seconds=wall,
    )


def main(mode, pin, *previous):
    priors = s.TREATMENTS[: s.TREATMENTS.index(mode)]
    t, b = s.begin(
        mode,
        *prepare.bindings(),
        c.check(
            s.A / "alignment.md",
            "2420f1109a6c7dd11289896de638d0ed1d9643742033126598ae2984fba309ec",
        ),
        s.path("prepare"),
        *[s.path(k) for k in priors],
        gpu=True,
    )
    data = s.read("prepare", pin)
    assert data["verified"]
    board = s.energy.energy()
    with np.load(s.file(data, prepare.TABLE), allow_pickle=False) as z:
        x = dict(z)
        prepare.validate(x)
        table = Table(x, "cuda")
    offline = {}

    def retain(net):
        offline[mode + "-analysis.safetensors"] = save(
            {k: v.detach().cpu() for k, v in net.state_dict().items()}
        )

    net, summary = fit(table, mode, after_fit=retain)
    assert len(offline) == int(mode in ("predict", "displaced"))
    for arm, old in zip(priors, previous, strict=True):
        r = s.read(arm, old)
        assert r["verified"] and r["prepare"] == pin
        s.file(r, filename(arm))
        for k in ("order", "visits", "baseline", "updates", "epochs", "batch"):
            assert r["fit"][k] == summary[k]
        if arm != "match":
            assert r["fit"]["parameters"] == summary["parameters"]
            assert r["fit"]["initial"] == summary["initial"]
    raw = save(net.cpu().state_dict())
    f = filename(mode)
    files = {f: c.install(s.W / f, lambda stream: stream.write(raw))}
    for key, value in offline.items():
        files[key] = c.install(s.W / key, lambda stream: stream.write(value))
        assert c.digest(value) == files[key]
    fresh = Predictor(mode != "match")
    fresh.load_state_dict(load(c.check(s.W / f, files[f]).read_bytes()), strict=True)
    assert all(
        torch.equal(a, d)
        for a, d in zip(fresh.parameters(), net.parameters(), strict=True)
    )
    s.finish(
        mode,
        t,
        b,
        board=board,
        prepare=pin,
        prior=list(previous),
        files=files,
        fit=summary,
        bytes=len(raw),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
