"""Read the training ink once and fit all three fixed decision models."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import gc
import math
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file, load_file

from equisymbol import parallel_vacancy as m
from research.unbound_ink import scale as old
from research.visual_calibration.fit import train as prior
from research.visual_support import read as reading
from . import source as s
from .source import c, OUT, HERE, HOME, BANK

MODEL = Path("equisymbol/parallel_vacancy.py")
WEIGHTS = HOME / "weights"
SEED = 1200447
EPOCHS = 5
METHOD = "7307b379ea7f9c991350929d7ffdc69c21cc1d562a97f1cd910a2dd0b973292d"
SCALE = "93077a6dddb836efaed51d05684cfcbc4f8e9099cdcd5ca0ab2067c718a32dab"
BATCH = 32


def inputs(source, method, proof):
    if METHOD != method:
        raise ValueError("Wrong schedule")
    c.PIN(OUT / "method.md", method)
    c.PIN(OUT / "proof.json", proof)
    record = s.release(source)
    earlier = old.release(SCALE)
    return dict(
        course=source,
        method=method,
        proof=proof,
        previous=SCALE,
        old=earlier["bindings"],
        inputs=record["files"],
        code=c.ENGINE(
            HERE / "train.py",
            MODEL,
            HERE / "source.py",
            "research/unbound_ink/scale.py",
            "research/visual_support/read.py",
            "research/quote_or_silence/train.py",
            "equisymbol/unbound_ink.py",
            "equisymbol/interval_numerics.py",
            "tests/test_parallel_vacancy.py",
            "tests/test_parallel_vacancy_train.py",
        ),
    )


class Course:
    batch = reading.Course.batch

    def __init__(self, record, lexicon, device):
        folder = BANK / "train"
        rows = np.fromfile(folder / "index", c.base.paths.INDEX)
        assert len(rows) == record["projection"]["rows"] and (rows["count"] == 1).all()
        assert np.array_equal(rows["address"], np.arange(len(rows)))
        ink = np.memmap(folder / "keys", dtype="<u2", mode="c")
        address = np.fromfile(BANK / "visual", dtype="<u2")
        order = np.stack([rows["q"], rows["p"]], 1)
        assert order.sum() == len(ink) and int(address.max()) < len(lexicon.scores)
        self.n = len(rows)
        self.device = device
        lengths = order.sum(1)
        segments = np.empty(self.n, np.int64)
        flags = np.empty(len(ink), "<i2")
        words = np.ones((self.n, 966), "<i2")
        for j in range(0, self.n, 2048):
            z = order[j : j + 2048]
            off = int(rows[j]["start"])
            end = off + int(z.sum())
            grouped = lexicon.group(address[ink[off:end]], z)
            assert grouped.owners.max() < 32768 and grouped.words.max() < 32768
            flags[off:end] = grouped.owners
            words[j : j + len(z), : grouped.words.shape[1]] = grouped.words
            segments[j : j + len(z)] = grouped.lengths
        indexes = np.lexsort((lengths, segments))
        self.plan = [
            (ii, int(lengths[ii].max()), int(segments[ii].max()))
            for ii in np.array_split(indexes, math.ceil(len(rows) / BATCH))
        ]
        self.plan.sort(key=lambda x: x[1] * x[2], reverse=True)

        def to(x):
            return torch.from_numpy(x).to(device)

        self.ink = to(ink.view("<i2"))
        self.shape = to(flags)
        self.words = to(words)
        self.layout = reading.batches.transfer(
            folder / "layout", "u1", (-1, 18), device
        )
        self.rows = to(rows.view("<u4").reshape(-1, 6).astype(np.int64))
        self.optics = to(np.load(BANK / "bank.npy", allow_pickle=False))
        self.stops = torch.arange(960, device=device)
        self.gold = to(np.fromfile(folder / "sites", "<i4").astype(np.int64))
        assert (
            len(self.layout) == len(ink)
            and self.ink.min() > 0
            and len(self.gold) == self.n
        )
        self.counts = dict(
            runs=int(segments.sum()),
            marks=int(lengths.sum()),
            largest_marks=int(lengths.max()),
            largest_runs=int(segments.max()),
            batches=len(self.plan),
        )


def origin(data, natural):
    a = data.rows[:, 0].cpu().numpy()
    if not np.all(a[natural:] == 1):
        raise ValueError("Wrong script")
    a[natural:] = 2
    return a


def weights(group, present):
    w = np.zeros(len(group), np.float64)
    for j in range(3):
        idx = group == j
        if not idx.any():
            continue
        for truth in (True, False):
            mask = idx & (present == truth)
            if not mask.any():
                raise ValueError("One polarity missing")
            w[mask] = (6 if j == 1 else 1) * idx.sum() / (2 * mask.sum())
    assert np.all(w > 0)
    return (w / w.mean()).astype(np.float32)


def schedule(n, pairs):
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 4
        or (
            len(pairs)
            and (
                pairs.min() < 0
                or pairs.max() >= n
                or len(np.unique(pairs)) != pairs.size
            )
        )
    ):
        raise ValueError("Invalid matching")
    alone = np.setdiff1d(np.arange(n), pairs.flatten())
    rng = np.random.default_rng(SEED)
    result = []
    for ep in range(EPOCHS):
        part = []
        for block, paired in ((pairs, True), (alone, False)):
            perm = rng.permutation(block).flatten()
            for j in range(0, len(perm), 64):
                part.append((perm[j : j + 64].astype(np.int64), paired, ep))
        assert np.array_equal(
            np.sort(np.concatenate([a for a, _, _ in part])), np.arange(n)
        )
        result.extend(part[i] for i in rng.permutation(len(part)))
    h = sha256()
    for a, b, i in result:
        h.update(bytes([b, i, len(a)]))
        h.update(a.astype("<i4").tobytes())
    return result, h.hexdigest()


def rate(k, total):
    assert 1 <= k <= total
    warm = math.ceil(total * 0.05)
    if k <= warm:
        return 0.0003 * k / warm
    return 0.0003 * (0.525 + 0.475 * math.cos(math.pi * (k - warm) / (total - warm)))


def summarize(y, group):
    values = y.tolist()
    return {
        name: dict(
            Counter(
                ("hit", "miss", "absent")[values[i]] for i in np.flatnonzero(group == j)
            )
        )
        for j, name in enumerate(("en", "zh", "parallel"))
    }


@torch.no_grad()
def extract(net, data, limited=False):
    t = perf_counter()
    n = data.n
    x = torch.empty(n, m.WIDTH, dtype=torch.float32, device=data.device)
    y = torch.full((n,), -1, dtype=torch.long, device=data.device)
    seen = torch.zeros_like(y)
    parts = data.plan
    if limited:
        parts = [parts[0], parts[-1]]
    for i in range(len(parts)):
        j = i if not limited or i == 0 else len(data.plan) - 1
        ids, field = data.batch(j)
        pred, measurements, features = m.observe(net, field)
        if i == 0 or limited:
            best, scores = m.legacy.measure(net, field)
            assert torch.equal(best, pred) and torch.equal(scores, measurements)
        gold = data.gold[ids]
        target = torch.where(
            gold < 0, 2, (pred - field.sizes[:, 0] * m.W != gold).long()
        )
        x.index_copy_(0, ids, features)
        y.index_copy_(0, ids, target)
        seen.index_add_(0, ids, torch.ones_like(ids))
        if i % 256 == 0:
            print("photometry", i, len(parts), round(perf_counter() - t, 2), flush=True)
    if limited:
        good = seen == 1
        x, y = x[good], y[good]
    elif not (seen == 1).all():
        raise ValueError("Missing observations")
    for part in x.split(8192):
        if not part.isfinite().all():
            raise ArithmeticError("Invalid visual state")
    assert y.min() >= 0 and y.max() <= 2
    return x, y, perf_counter() - t


def start(device):
    torch.manual_seed(SEED)
    model = m.Evidence().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
    )
    return model, optimizer


def update(model, opt, x, y, w, matched, k, total):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = rate(k, total)
    out = model(x)
    raw = m.loss(out, y, w, matched)
    raw.backward()
    g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch._assert_async(torch.isfinite(raw) & torch.isfinite(g), "Nonfinite gradient")
    opt.step()
    return torch.stack(
        [raw.detach(), g, (m.event_logs(out.detach()).argmax(1) == y).float().sum()]
    )


def trial(x, y):
    model, opt = start(x.device)
    first = prior.signature(model)
    result = []
    # Four ordered rows here test derivatives only, without a semantic pairing.
    length = len(x) - len(x) % 4
    w = torch.ones(length, device=y.device)
    for i in range(6):
        result.append(
            update(model, opt, x[:length], y[:length], w, i % 2 == 1, i + 1, 100)
        )
        assert all(
            t.grad is not None and torch.isfinite(t.grad).all()
            for t in model.parameters()
        )
    assert prior.signature(model) != first
    return dict(
        discarded=True,
        initial=first,
        history=torch.stack(result).tolist(),
        learnable=sum(p.numel() for p in model.parameters()),
    )


def fit(x, y, group, pairs, arm, initial, dst):
    t = perf_counter()
    device = x.device
    n = int((group != 2).sum()) if arm == "natural" else len(x)
    records = pairs[:0] if arm == "natural" else pairs
    plan, order = schedule(n, records)
    model, opt = start(device)
    assert prior.signature(model) == initial
    weight = torch.as_tensor(
        weights(group[:n], y[:n].cpu().numpy() != 2), device=device
    )
    history = []
    total = len(plan)
    epoch_scores = []
    steps = 0
    for k, (ids, complete, epoch) in enumerate(plan, 1):
        i = torch.as_tensor(ids, device=device)
        val = update(
            model, opt, x[i], y[i], weight[i], complete and arm == "matched", k, total
        )
        epoch_scores.append(val)
        if k == total or epoch != plan[k][2]:
            a = torch.stack(epoch_scores).sum(0).tolist()
            history.append(
                dict(
                    epoch=epoch + 1,
                    batches=len(epoch_scores),
                    loss=a[0] / len(epoch_scores),
                    average_norm=a[1] / len(epoch_scores),
                    correct=int(a[2]),
                    seconds=perf_counter() - t,
                )
            )
            print(arm, history[-1], flush=True)
            steps += len(epoch_scores)
            epoch_scores = []
    assert steps == total and len(history) == EPOCHS
    assert {int(t["step"]) for t in opt.state.values()} == {total}
    assert len(opt.state) == len(list(model.parameters()))
    assert all(t.isfinite().all() for t in model.parameters())
    final = prior.signature(model)
    assert final != initial
    model.eval().requires_grad_(False)
    path = dst / (arm + ".safetensors")
    save_file(model.state_dict(), str(path))
    new = m.Evidence().to(device)
    new.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    new.eval().requires_grad_(False)
    assert prior.signature(new) == final and torch.equal(new(x[:64]), model(x[:64]))
    torch.cuda.synchronize()
    return new, dict(
        initial=initial,
        final=final,
        order=order,
        epochs=history,
        n=n,
        presentations=n * EPOCHS,
        steps=steps,
        quartets=len(records) * EPOCHS,
        paired_terms=len(records) * EPOCHS if arm == "matched" else 0,
        seconds=perf_counter() - t,
        weights=s.sha(path),
        bytes=path.stat().st_size,
    )


@torch.no_grad()
def calibrate(eye, models):
    data, assigned = old.training(eye)
    x, y, t = extract(eye.net.reader, data)
    assert len(x) == 658 and len(assigned) == 658
    logit = {}
    ranks = {}
    limits = {}
    hit = (y == 0).cpu().numpy()
    for k, net in models.items():
        z = m.hit_odds(net(x)).tolist()
        logit[k] = z
        ranks[k] = m.legacy.v.quantiles(z, hit, assigned)
        limits[k] = [r["cut"] for r in ranks[k]]
    payload = [
        dict(group=int(g), hit=bool(h), scores={k: v[i] for k, v in logit.items()})
        for i, (g, h) in enumerate(zip(assigned, hit, strict=True))
    ]
    return limits, ranks, payload, t


def limits(raw):
    checks = {
        k: m.legacy.v.quantiles(
            [r["scores"][k] for r in raw],
            [r["hit"] for r in raw],
            [r["group"] for r in raw],
        )
        for k in m.ARMS
    }
    return {k: [r["cut"] for r in x] for k, x in checks.items()}, checks


def release(pin):
    record = c.admit(OUT / "fit.json", pin)
    b = record["bindings"]
    assert inputs(b["course"], b["method"], b["proof"]) == b
    assert record["complete"] and set(record["models"]) == set(m.ARMS)
    for arm, stats in record["models"].items():
        c.PIN(WEIGHTS / (arm + ".safetensors"), stats["weights"])
        assert stats["n"] * EPOCHS == stats["presentations"]
    raw = list(s.load_rows(WEIGHTS / "calibration.gz", record["calibration"]))
    assert len(raw) == 658 and limits(raw) == (record["limits"], record["ranks"])
    return record


def main(mode, source, method, proof, test=None):
    m.legacy.strict.prepare()
    t = perf_counter()
    cg = c.bounds(20, True)
    if (
        mode not in ("trial", "fit")
        or (mode == "fit") != bool(test)
        or (OUT / (mode + ".json")).exists()
        or WEIGHTS.exists()
    ):
        raise ValueError("Need a fresh fitting directory and independent trial")
    bind = inputs(source, method, proof)
    record = c.read(OUT / "source.json")
    if test:
        saved = c.admit(OUT / "trial.json", test)
        assert saved["bindings"] == bind and saved["discarded"]
    old.old.old.base.numerical()
    with TemporaryDirectory(dir=HOME) as tmp, old.job(0.94) as w:
        opening = old.energy(w.gpus)
        folder = Path(tmp) / "fits"
        folder.mkdir()
        eye, _ = old.open_eye(bind["old"], w.device, False)
        reader = eye.net.reader
        data = Course(record, eye.net.attention.lexicon, w.device)
        groups = origin(data, record["natural"])
        print("inventory", data.counts, flush=True)
        x, y, observed = extract(reader, data, not test)
        results = dict(
            fields=data.counts,
            observation_s=observed,
            observations=len(x),
            bytes=x.numel() * x.element_size(),
            proposal=eye.net.inventory(),
        )
        if not test:
            results.update(trial(x, y))
        else:
            assert data.counts == saved["fields"]
            pairs = np.fromfile(BANK / "pairs", "<i4").reshape(-1, 4)
            yy = y.cpu().numpy()
            assert len(pairs) == record["groups"]["pairs"]
            assert np.all((yy[pairs] == 2) == np.array([False, True, False, True]))
            assert np.all(groups[pairs] == np.array([0, 0, 2, 2]))
            results.update(
                census=summarize(yy, groups), trial=test, learnable=saved["learnable"]
            )
            del data
            gc.collect()
            models = {}
            output = {}
            for k in m.ARMS:
                models[k], output[k] = fit(
                    x, y, groups, pairs, k, saved["initial"], folder
                )
            assert output["parallel"]["order"] == output["matched"]["order"]
            assert output["matched"]["final"] != output["parallel"]["final"]
            cuts, ranks, raw, elapsed = calibrate(eye, models)
            assert limits(raw) == (cuts, ranks)
            results.update(
                models=output,
                limits=cuts,
                ranks=ranks,
                calibration_s=elapsed,
                calibration=s.former.save_rows(folder / "calibration.gz", raw),
                complete=True,
            )
        results["cost"] = prior.usage(cg, t, w, opening)
        assert inputs(source, method, proof) == bind
        if test:
            folder.rename(WEIGHTS)
        s.write(OUT / (mode + ".json"), dict(stage=mode, bindings=bind, **results))


if __name__ == "__main__":
    main(*sys.argv[1:])
