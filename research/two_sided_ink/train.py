"""Controlled learning of the same missing sites with a dense and a product map."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import sys
import math
import gc
import torch
import numpy as np
from torch.nn import functional as F
from safetensors.torch import save as dump, load_file
from equisymbol.side_predictor import Reader, N, H, W, T
from . import course as src, study as s
from .study import c


def weights(net):
    stamp = sha256()
    for name, p in sorted(net.state_dict().items()):
        stamp.update(name.encode() + p.detach().cpu().contiguous().numpy().tobytes())
    return stamp.hexdigest()


def initial(method, hole):
    torch.manual_seed(s.SEED)
    model = Reader(method, hole)
    return model, dict(
        original=weights(model),
        common=weights(model.context),
        state=sum(p.numel() for p in model.parameters()),
        code=sum(p.numel() for p in model.code.parameters()),
    )


def addresses(d):
    bank = np.memmap(s.file(d, src.WINDOWS), dtype="<i2", mode="c").reshape(-1, T)
    schedule = np.load(s.file(d, src.SCHEDULE), allow_pickle=False)
    assert schedule.shape == (d["steps"], s.BATCH) and bank.shape == (d["windows"], T)
    return bank, schedule


def probes(v, hole, rng):
    size = v.shape
    u = torch.rand(size, generator=rng, device=v.device)
    replacement = torch.randint(N - 1, size, generator=rng, device=v.device)
    replacement = replacement + (replacement >= hole)
    direction = torch.rand(size, generator=rng, device=v.device)
    increment = (
        torch.randint(
            1, 2 * (H - 1) * (W - 1) + 1, size, generator=rng, device=v.device
        )
        - 1
    )
    rows = v // W
    cols = v % W
    axis = torch.where(
        direction < 0.5,
        ((rows + 1 + increment % (H - 1)) % H) * W + cols,
        rows * W + ((cols + 1 + increment % (W - 1)) % W),
    )
    corrupt = torch.where(
        u < 0.1, hole, torch.where(u < 0.2, replacement, torch.where(u < 0.3, axis, v))
    )
    corrupt = torch.where(v == hole, hole, corrupt)
    take = torch.arange(0, T, 4, device=v.device)[None] + torch.randint(
        4, (size[0], T // 4), generator=rng, device=v.device
    )
    return corrupt, take


def rate(i, n):
    warm = math.ceil(n / 20)
    if i < warm:
        return 0.001 * (i + 1) / warm
    return 0.00055 + 0.00045 * math.cos(math.pi * (i + 1 - warm) / (n - warm))


def teach(net, v, rng, optimizer, lr):
    noisy, loc = probes(v, net.hole, rng)
    targets = v.gather(1, loc)
    mask = targets != net.hole
    labels = targets.masked_fill(~mask, -100)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        scores = net(noisy, loc)
        cost = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="sum")
        loss = cost / mask.sum().clamp_min(1)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    optimizer.step()
    with torch.no_grad():
        exact = ((scores.argmax(-1) == labels) & mask).sum()
        trace = torch.stack((loss, norm, mask.sum(), exact, (v != noisy).sum()))
    return trace


def optimizer(net):
    return torch.optim.AdamW(
        net.parameters(), lr=0.001, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )


@torch.no_grad()
def replay(model, raw):
    model.eval()
    batch = raw[:2].long()
    pos = torch.tensor([[0, 20, 42, 63]] * 2)
    value = model(batch, pos)
    idx = (batch + 1) % N
    drift = 0.0
    for i in range(pos.size(1)):
        changed = batch.clone()
        j = int(pos[0, i])
        changed[:, j] = idx[:, j]
        alt = model(changed, pos)
        assert torch.equal(value[:, i], alt[:, i])
        other = pos[0] != j
        m = torch.arange(N) != model.hole
        drift = max(
            drift,
            float((value[:, other][:, :, m] - alt[:, other][:, :, m]).abs().max()),
        )
    assert drift > 0 and torch.equal(model.cache()(batch, pos), value)
    return dict(unchanged=8, other_max=drift, cached=True)


def pilot(pin):
    t, b = s.begin("pilot", c.check(s.path("course"), pin), gpu=True)
    torch.set_num_threads(1)
    board = s.energy.energy()
    d = s.read("course", pin)
    x, p = addresses(d)
    records = {}
    for method in s.NEW:
        model, info = initial(method, d["hole"])
        batch = torch.from_numpy(x[p[0]])
        check = replay(model, batch)
        net = model.train().cuda()
        opt = optimizer(net)
        g = torch.Generator(device="cuda").manual_seed(s.SEED + 1)
        trace = []
        for i in range(6):
            v = torch.from_numpy(x[p[i]]).to("cuda", dtype=torch.long)
            r = teach(net, v, g, opt, rate(i, len(p)))
            trace.append(r.detach().tolist())
            assert all(
                w.grad is not None and torch.isfinite(w.grad).all()
                for w in net.parameters()
            )
        assert np.isfinite(trace).all() and min(q[1] for q in trace) > 0
        post = weights(net)
        assert post != info["original"] and initial(method, d["hole"])[1] == info
        records[method] = dict(start=info, replay=check, trace=trace, discarded=post)
        del net, model, opt, batch, r, v, g
        gc.collect()
        torch.cuda.empty_cache()
    assert records["product"]["start"]["common"] == records["dense"]["start"]["common"]
    s.finish(
        "pilot", t, b, board=board, course=pin, methods=records, verified=True, files={}
    )


def model_name(method):
    return method + ".safetensors"


def restored(method, doc, hole):
    model = Reader(method, hole)
    model.load_state_dict(
        load_file(s.file(doc, model_name(method)), device="cpu"), strict=True
    )
    assert weights(model) == doc["terminal"]
    return model.eval().cache()


def run(method, pin, *earlier):
    assert method in s.NEW and len(earlier) == s.NEW.index(method)
    trial = s.read("pilot", pin)
    refs = [s.read(name, ref) for name, ref in zip(s.NEW, earlier)]
    t, b = s.begin(
        method,
        c.check(s.path("pilot"), pin),
        c.check(s.path("course"), trial["course"]),
        *[s.path(name) for name, _ in zip(s.NEW, earlier)],
        gpu=True,
    )
    torch.set_num_threads(1)
    board = s.energy.energy()
    d = s.read("course", trial["course"])
    assert trial["verified"] and d["verified"]
    x, p = addresses(d)
    net, info = initial(method, d["hole"])
    assert info == trial["methods"][method]["start"]
    opt = optimizer(net.cuda())
    g = torch.Generator(device="cuda").manual_seed(s.SEED + 1)
    trace = torch.empty((len(p), 5), device="cuda")
    data = torch.from_numpy(x).to("cuda")
    order = torch.from_numpy(p).to("cuda", dtype=torch.long)
    torch.cuda.synchronize()
    tic = perf_counter()
    for i in range(len(p)):
        trace[i] = teach(
            net, data.index_select(0, order[i]).long(), g, opt, rate(i, len(p))
        )
        if (i + 1) % 1024 == 0 or i + 1 == len(p):
            start = i - i % 1024
            mean = trace[start : i + 1].mean(0).tolist()
            assert np.all(np.isfinite(mean))
            print(
                method,
                i + 1,
                len(p),
                round(mean[0], 5),
                round(mean[3] / mean[2], 4),
                round(perf_counter() - tic, 3),
                flush=True,
            )
    torch.cuda.synchronize()
    seconds = perf_counter() - tic
    z = trace.cpu().numpy()
    assert np.all(np.isfinite(z)) and np.all(z[:, 2] > 0)
    terminal = weights(net)
    noise = c.digest(z[:, [2, 4]].astype("<i4").tobytes())
    ending = c.digest(g.get_state().cpu().numpy().tobytes())
    assert terminal != info["original"]

    def section(arr):
        return dict(
            targets=int(arr[:, 2].sum(dtype=np.float64)),
            correct=int(arr[:, 3].sum(dtype=np.float64)),
            nats=float(np.average(arr[:, 0].astype(np.float64), weights=arr[:, 2])),
            max_norm=float(arr[:, 1].max()),
        )

    files = {}
    name = model_name(method)
    payload = dump(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    )
    files[name] = c.install(s.W / name, lambda f: f.write(payload))
    trace_name = method + "-updates.npy"
    files[trace_name] = c.install(
        s.W / trace_name, lambda f: np.save(f, z, allow_pickle=False)
    )
    restored_net = restored(method, dict(files=files, terminal=terminal), d["hole"])
    check = replay(restored_net, torch.from_numpy(x[p[0]]))
    for other in refs:
        assert (
            other["verified"]
            and other["pilot"] == pin
            and other["noise"] == noise
            and other["ending"] == ending
        )
        assert other["initial"]["common"] == info["common"]
    s.finish(
        method,
        t,
        b,
        board=board,
        course=trial["course"],
        pilot=pin,
        earlier=list(earlier),
        steps=len(p),
        initial=info,
        terminal=terminal,
        noise=noise,
        ending=ending,
        replay=check,
        seconds=seconds,
        verified=True,
        files=files,
        first=section(z[:1024]),
        last=section(z[-1024:]),
        all=section(z),
        trace=["nats", "norm", "targets", "right", "different"],
    )


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot(sys.argv[2])
    else:
        run(*sys.argv[1:])
