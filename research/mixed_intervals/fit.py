"""Learn the same extraction rule in the full-query and hidden-query conditions."""

import math
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save, load_file
from equisymbol.mixed_intervals import edges
from . import course, observe, study as s
from .study import c

CODE = [*observe.CODE, s.R / "fit.py"]
EPOCHS = 10
BATCH = 24
POLICIES = ("read", "before")


def schedule(lengths, generator):
    order = np.argsort(lengths, kind="stable")
    plan = []
    for i in range(0, len(order), BATCH * 6):
        perm = generator.permutation(order[i : i + BATCH * 6])
        plan.extend(perm[j : j + BATCH].tolist() for j in range(0, len(perm), BATCH))
    generator.shuffle(plan)
    assert sorted(sum(plan, [])) == list(range(len(lengths)))
    return plan


def eta(step, steps):
    if not 1 <= step <= steps:
        raise ValueError("Training step outside schedule")
    x = step / steps
    return 0.002 * (
        x / 0.05 if x <= 0.05 else 0.55 + 0.45 * math.cos(math.pi * (x - 0.05) / 0.95)
    )


def sample(items, index, arm):
    n = len(items)
    queries = []
    for i, item in enumerate(items):
        size, runs = item["glyphs"], item["runs"]
        for side in (0, 1):
            position = 2 if arm == "before" else side
            q = index[i + n * position]
            assert (q["row"], q["position"]) == (i, position)
            a = q["offset"]
            b = a + edges.HEADS * runs
            e = b + 2 * edges.AUX * size
            assert e + 2 * size == q["end"]
            lo, hi = item["interval"][side]
            assert 0 <= lo < hi <= size and hi - lo <= edges.WINDOW
            queries.append((size, runs, a, b, e, lo, hi))
    return queries


def pack(raw, rows, indices):
    gpu = raw.device
    group = [rows[i] for i in indices]
    n = max(x[0] for x in group)
    r = max(x[1] for x in group)
    lengths, runs, az, ax, aj, lo, hi = torch.tensor(group, device=gpu).T

    def offsets(block, start, width, end):
        ii = torch.arange(width, device=gpu)[None, :]
        return start[:, None] + ii.minimum(end[:, None] - 1) * block

    z = raw[
        (
            offsets(edges.HEADS, az, r, runs)[:, :, None]
            + torch.arange(edges.HEADS, device=gpu)
        ).long()
    ]
    f16 = raw.view(torch.float16)
    q = offsets(edges.AUX, ax // 2, n, lengths)
    x = f16[q[:, :, None] + torch.arange(edges.AUX, device=gpu)]
    j = raw.view(torch.int16)[offsets(1, aj // 2, n, lengths)].long()
    return (z, x, j, lengths), lo, hi


def train(raw, qs, arm):
    start = perf_counter()
    torch.manual_seed(s.SEED)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    model = edges.Reader().to(raw.device).train()
    init = c.digest(save(model.state_dict()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    steps = EPOCHS * ((len(qs) + BATCH - 1) // BATCH)
    k = 0
    epochs = []
    for epoch in range(EPOCHS):
        plan = schedule([q[0] for q in qs], rng)
        loss_sum = 0.0
        max_grad = 0.0
        for indices in plan:
            k += 1
            opt.param_groups[0]["lr"] = eta(k, steps)
            batch, lo, hi = pack(raw, qs, indices)
            opt.zero_grad(set_to_none=True)
            loss = edges.loss(model(*batch), batch[-1], lo, hi).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            loss_sum += float(loss.detach()) * len(indices)
            max_grad = max(max_grad, float(norm))
        mean = loss_sum / len(qs)
        assert math.isfinite(mean) and math.isfinite(max_grad)
        print(
            arm,
            epoch + 1,
            k,
            round(mean, 5),
            round(perf_counter() - start, 3),
            flush=True,
        )
        epochs.append(dict(loss=mean, gradient=max_grad, order=c.digest(repr(plan))))
    assert k == steps
    model.eval()
    return model, dict(
        step=k,
        examples=len(qs) * EPOCHS,
        epochs=epochs,
        initial=init,
        params=sum(v.numel() for v in model.parameters()),
        seconds=perf_counter() - start,
    )


def load(doc, key, device):
    model = edges.Reader()
    model.load_state_dict(
        load_file(str(s.file(doc, key + ".safetensors"))), strict=True
    )
    return model.eval().to(device)


def main(pin):
    t, b = s.begin("fit", *CODE, c.check(s.path("observe"), pin), gpu=True)
    captured = s.read("observe", pin)
    training = s.read("course", captured["course"])
    items = list(s.rows(training, course.TARGETS))
    index = list(s.rows(captured, observe.ROWS))
    path = s.file(captured, observe.BANK)
    assert len(items) == training["pairs"] and len(index) == 3 * len(items)
    start = 0
    for q in sorted(index, key=lambda r: r["offset"]):
        assert q["offset"] == start
        start = q["end"]
    assert start == path.stat().st_size
    meter = observe.write.prior.original.earlier.energy.energy()
    raw = torch.from_file(str(path), shared=False, size=start, dtype=torch.int8).cuda()
    files = {}
    totals = {}
    for key in POLICIES:
        qs = sample(items, index, key)
        model, details = train(raw, qs, key)
        name = key + ".safetensors"
        data = save(model.state_dict())
        files[name] = c.install(s.W / name, lambda f: f.write(data))
        copy = load({"files": files}, key, "cuda")
        for x, y in zip(model.parameters(), copy.parameters(), strict=True):
            assert torch.equal(x, y) and torch.isfinite(x).all()
        totals[key] = details
    a, d = totals.values()
    assert (
        a["initial"] == d["initial"]
        and a["step"] == d["step"]
        and a["params"] == d["params"]
    )
    assert [r["order"] for r in a["epochs"]] == [r["order"] for r in d["epochs"]]
    s.finish(
        "fit",
        t,
        b,
        board=meter,
        observe=pin,
        course=captured["course"],
        files=files,
        seed=s.SEED,
        weights=totals,
        body=captured["body"],
        bytes=start,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
