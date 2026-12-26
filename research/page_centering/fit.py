"""Learn three backgrounds from training photos alone. No test question bank."""

from collections import Counter
from hashlib import sha256
from itertools import product
import os
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import page_search as p, page_centering as m
from research.page_search import features
from research.reading_field import study as gpu
from research.visual_dialogue import common as c, learn
from . import study as s


def sequence(rows, lib):
    return sorted(
        (i for i, r in enumerate(rows) if r["library"] == lib),
        key=lambda i: sha256(f"{s.SEED}/{rows[i]['row']}".encode("ascii")).digest(),
    )


def sample(q, rng):
    z = np.floor((np.arange(4) + rng.random(4)) * len(q) / 4).astype(np.int64)
    assert 0 <= z.min() <= z.max() < len(q)
    return q[z]


def divide(rows, read, net, dev, rng):
    queries = {}
    sets = {}
    style = []
    for lib in s.FAMILIES:
        chosen = sequence(rows, lib)
        calibration = []
        draws = []
        means = []
        for j, i in enumerate(chosen):
            row = rows[i]
            x, y, z = read(i).split(row["sizes"])
            a, b = net(y.to(dev)), net(z.to(dev))
            if j < 192:
                calibration.append((net.encode(x.to(dev)), a, b))
            else:
                for view in [a, b]:
                    q = view.cpu()
                    draws.append(sample(q, rng))
                    means.append(q.double().mean(0))
        assert len(calibration) == 192 and len(draws) == 2 * (len(chosen) - 192)
        queries[lib] = torch.cat(draws)
        style.append(torch.stack(means).mean(0))
        sets[lib] = calibration
        print(lib, len(queries[lib]), len(calibration), flush=True)
    return queries, torch.stack(style).float(), sets


def nearest(x, z):
    return (
        (x.square().sum(1))[:, None] + z.square().sum(1)[None, :] - 2 * (x @ z.T)
    ).argmin(1)


def update(x, labels, k):
    totals = torch.bincount(labels, minlength=k)
    summed = x.new_zeros(k, x.shape[1])
    summed.index_add_(0, labels, x)
    return summed / totals.clamp_min(1)[:, None], totals


def cluster(positions, rng, k=m.WORDS):
    # Double-precision reductions on one CPU. No released individual centres.
    x = positions.flatten(1).double()
    z = x[rng.permutation(len(x))[:k]]
    if len(z) != k:
        raise ValueError("Insufficient background patches")
    for _ in range(8):
        ids = nearest(x, z)
        candidate, n = update(x, ids, k)
        z = torch.where(n[:, None] > 0, candidate, z)
    large = n >= 8
    if not large.any():
        raise ValueError("No pooled cluster")
    keep = large[ids]
    if not keep.all():
        slots = large.nonzero().flatten()
        ids[~keep] = slots[nearest(x[~keep], z[large])]
    z, n = update(x, ids, k)
    assert (n[~large] == 0).all() and n.sum() == len(x)
    assert torch.allclose((z * n[:, None]).sum(0), x.sum(0), atol=1e-10, rtol=1e-12)
    err = (x - z[ids]).square().sum(1).mean()
    return (z[large].view(-1, p.GROUPS, p.N).float(), n[large]), dict(
        codes=int(large.sum()),
        small=int((~keep).sum()),
        min_mass=int(n[large].min()),
        patches=len(x),
        mse=float(err),
    )


def training_scores(model, sets):
    values = []
    assigned = {}
    truth = []
    for lib, group in sets.items():
        pages = [t[0] for t in group]
        offsets = model.index(pages)
        counts = Counter()
        for i, (_, x, y) in enumerate(group):
            for q in (x, y):
                r = p.solve(q, pages)
                k = model.style(q)
                counts[k] += 1
                truth.append(k)
                values.append(
                    [
                        m.winner(
                            m.scores(r.scores, offsets[k], len(q), model.mass[k], a)
                        )
                        == i
                        for a in range(9)
                    ]
                )
        assigned[lib] = [counts[i] for i in range(3)]
    return np.array(values, bool), np.array(truth, dtype=np.int64), assigned


def choose(values, styles):
    # One global rule. Different questions on the same page may have different styles.
    if (
        values.shape != (len(styles), 9)
        or len(styles) % 2
        or not len(styles)
        or styles.min() < 0
        or styles.max() >= 3
    ):
        raise ValueError("Pair and grid mismatch")

    def total(t):
        z = values[np.arange(len(styles)), np.asarray(t)[styles]].reshape(-1, 2)
        return int(z.all(1).sum()), int(z.sum())

    def key(t):
        a, b = total(t)
        return -a, -b, sum(t), t

    result = min(product(range(9), repeat=3), key=key)
    return result, dict(
        before=total((0,) * 3),
        unit=total((4,) * 3),
        after=total(result),
        n=len(styles),
        grid=9**3,
    )


@torch.inference_mode()
def main(pin):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    t = s.begin("fit", True)
    assert pin == s.SOURCE and not s.WEIGHTS.exists() and not s.SAMPLES.exists()
    fit = s.base.read("fit", pin)
    enc = s.base.read("features", fit["features"])
    b = fit["bindings"] | s.bind(
        s.base.path("fit"), s.R / "fit.py", s.base.WEIGHTS, s.base.R / "features.py"
    )
    status = {}
    rng = np.random.default_rng(s.SEED)
    with features.reader(enc, "fit") as (rows, read), gpu.device(status) as dev:
        net = p.Alphabet.restore(
            c.check(s.base.WEIGHTS, fit["weights"]).read_bytes(), dev
        )
        assert learn.digest(net.state_dict()) == fit["terminal"]
        t0 = perf_counter()
        samples, mu, galleries = divide(rows, read, net, dev, rng)
        t1 = perf_counter()
        banks = []
        detail = {}
        for lib in s.FAMILIES:
            (q, n), info = cluster(samples[lib], rng)
            banks.append((q.to(dev), n.to(dev)))
            detail[lib] = info
        t2 = perf_counter()
        model = m.Center(mu, banks, (0,) * 3)
        v, u, assigned = training_scores(model, galleries)
        winners, scores = choose(v, u)
        model = m.Center(mu, banks, winners)
        code = model.dump()
        again = m.Center.restore(code, dev)
        assert again.quarters == winners and all(
            torch.equal(x, y) and torch.equal(w, n)
            for (x, w), (y, n) in zip(model.banks, again.banks, strict=True)
        )
        assert torch.equal(again.mu, model.mu)
        t3 = perf_counter()
    sig = c.install(s.SAMPLES, lambda f: f.write(save(samples)))
    published = c.install(s.WEIGHTS, lambda f: f.write(code))
    print(winners, scores, detail, flush=True)
    s.publish(
        "fit",
        t,
        b,
        gpu=status,
        base=pin,
        features=fit["features"],
        seed=s.SEED,
        training=detail,
        within=assigned,
        quarters=winners,
        selection=scores,
        calibration=192 * 3,
        pages=len(rows),
        samples=sig,
        weights=published,
        bytes=len(code),
        clocks=dict(sample=t1 - t0, cluster=t2 - t1, choose=t3 - t2),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
