"""Fit two identical neural heads with different physical reductions.

A forward tap on Lines is shared across training and the disjoint
calibration groups. All responses and all learned features stay private.
"""

import sys
from time import perf_counter
from dataclasses import dataclass

import numpy as np
import torch
from safetensors.torch import save, load
from scipy.special import expit
from scipy.optimize import minimize

from equisymbol import phrase_risk as eye
from research.screen_energy import readers
from research.stream_camera import emit as vision
from research.visual_support import course, read as data
from . import study as s, source
from .study import c

BATCH = 128
RECORDS = "train-signals.jsonl.gz"


def fit(x, y):
    assert x.ndim == 2 and y.shape == (len(x),) and set(y.tolist()) == {0.0, 1.0}
    n = x.shape[1]
    loc = x.mean(0)
    std = x.std(0)
    scale = np.where(std > 0, std, 1)
    data = (x - loc) / scale

    def loss(w):
        z = data @ w[:n] + w[n]
        out = np.logaddexp(0, z) - y * z
        d = expit(z) - y
        return float(out.sum() + 0.5 * (w[:n] @ w[:n])), np.r_[
            data.T @ d + w[:n], d.sum()
        ]

    result = minimize(
        loss,
        np.zeros(n + 1),
        method="BFGS",
        jac=True,
        options=dict(gtol=1e-8, maxiter=500),
    )
    grad = float(abs(result.jac).max())
    assert grad < 1e-5 and np.isfinite(result.x).all()
    params = dict(
        mean=loc.tolist(),
        scale=scale.tolist(),
        weight=result.x[:n].tolist(),
        intercept=float(result.x[n]),
    )
    restored = eye.Credibility.restore(params)
    expected = expit(data @ result.x[:n] + result.x[n])
    difference = float(np.max(abs(expected - [restored(z) for z in x])))
    assert difference < 1e-12
    return params, dict(
        iterations=int(result.nit),
        objective=float(result.fun),
        gradient=grad,
        probability_delta=difference,
    )


def name(mode):
    assert mode in s.ARMS
    return mode + ".safetensors"


def recover(blob, device):
    m = eye.Detector()
    m.load_state_dict(load(blob), strict=True)
    return m.eval().to(device).requires_grad_(False)


def restore(doc, device):
    models = {
        mode: recover(s.file(doc, name(mode)).read_bytes(), device) for mode in s.ARMS
    }
    scales = {k: eye.Credibility.restore(v) for k, v in doc["calibration"].items()}
    assert set(scales) == {*s.ARMS, "strength"}
    return models, scales


@dataclass
class Bank:
    signals: eye.View
    starts: torch.Tensor
    lengths: torch.Tensor
    positions: torch.Tensor

    @classmethod
    def from_parts(cls, parts, lengths):
        fields = eye.View(*(torch.cat(xs) for xs in zip(*parts, strict=True)))
        size = torch.cat(lengths)
        assert int(size.sum()) == len(fields.groups) == len(fields.width)
        assert len(fields.first) == len(fields.proposal) == len(size) and size.min() > 0
        assert all(torch.isfinite(v).all() and not v.requires_grad for v in fields)
        pos = torch.arange(int(size.max()), device=size.device)
        return cls(fields, size.cumsum(0) - size, size, pos)

    def get(self, order):
        part = self.signals
        length = self.lengths[order]
        j = self.positions[: int(length.max())]
        valid = j[None, :] < length[:, None]
        i = (self.starts[order, None] + j).masked_fill(~valid, 0)
        return eye.View(
            part.groups[i],
            part.width[i].masked_fill(~valid, 0),
            part.first[order],
            part.proposal[order],
        )


def course_plan(course, items):
    keep = np.zeros(course.n, dtype=bool)
    keep[items] = True
    out = []
    for j, n, p in course.plan:
        subset = j[keep[j]]
        if len(subset):
            out.append((subset, n, p))
    assert sorted(np.concatenate([u[0] for u in out])) == sorted(items)
    return out


def outcomes(result, sizes, gold):
    # Single-field decision, including competition from each of the bank words.
    z = result.span.flatten(1)
    v, j = z.max(1)
    start = j // eye.INTERVAL - sizes[:, 0]
    width = j % eye.INTERVAL + 1
    score = (v - z.logsumexp(1)) + result.first
    win = score >= result.word.max(1).values
    p = (
        (score - torch.cat([result.first[:, None], result.word], 1).logsumexp(1))
        .clamp_max(0.0)
        .exp()
    )
    correct = gold.eq(start * eye.INTERVAL + width - 1)
    return torch.stack(
        (start, width, p, win, correct, sizes[:, 0], sizes[:, 1], gold < 0), 1
    )


@torch.no_grad()
def scan(run, training):
    projection = course.dataset(s.COURSE)
    # The earlier training index uses its own addresses into the physical
    # phrase vocabulary. Refuse a generation with a different dictionary.
    spec = data.read(course.BASE)["files"]["phrases"]
    info = data.read(c.check(course.BASE.parent / spec["path"], spec["sha256"]))
    old = data.Lexicon(info["keys"], info["scores"])
    for attr in ("scores", "nodes", "first"):
        assert np.array_equal(getattr(old, attr), getattr(run.lexicon, attr))
    samples = data.Course("train", projection, run.lexicon, "cuda:0")
    samples.plan = course_plan(samples, training["items"])
    assert not run.scorer.training and not any(
        p.requires_grad for p in run.scorer.parameters()
    )
    lengths = []
    parts = []
    observed = []
    indices = []
    for k in range(len(samples.plan)):
        ids, f = samples.batch(k)
        bounds = torch.stack((torch.zeros_like(ids), f.sizes[:, 1]), 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result, v = eye.observe(run.scorer, f, bounds)
        used = v.width > 0
        lengths.append(used.sum(1))
        parts.append(
            eye.View(
                v.groups[used], v.width[used], v.first.contiguous().clone(), v.proposal
            )
        )
        observed.append(outcomes(result, f.sizes, samples.gold[ids]))
        indices.append(ids)
        if k % 250 == 0:
            print("observations", k, len(samples.plan), flush=True)
    table = torch.cat(observed).cpu().numpy()
    times = torch.cat(indices).cpu().numpy()
    bank = Bank.from_parts(parts, lengths)
    assert np.isfinite(table).all()
    idx = {int(v): i for i, v in enumerate(times)}
    rev = np.array([idx[k] for k in training["items"]])
    assert np.array_equal(training["absent"], table[rev, 7])
    assert np.all((table[:, 0] >= 0) & (table[:, 0] + table[:, 1] <= table[:, 6]))
    assert int(bank.signals.width.sum()) == int(table[:, 5].sum())
    return bank, table[rev], rev


def train(bank, rev, training, mode):
    assert mode in s.ARMS
    device = bank.positions.device
    torch.manual_seed(s.SEED)
    model = eye.Detector().to(device)
    n = sum(p.numel() for p in model.parameters())
    initial = c.digest(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    rng = np.random.default_rng(s.SEED)
    target = torch.tensor(training["absent"], device=device, dtype=torch.float32)
    indices = torch.tensor(rev, device=device)
    ix = np.flatnonzero(~training["reserved"])
    records = []
    for epoch in range(4):
        seq = rng.permutation(ix)
        total = torch.zeros((), device=device, dtype=torch.float64)
        seen = steps = 0
        for u in range(0, len(seq), BATCH):
            i = torch.tensor(seq[u : u + BATCH], device=device)
            v = bank.get(indices[i])
            opt.zero_grad(set_to_none=True)
            risk = eye.pool(model(v), v.width, mode)
            logloss = torch.nn.functional.binary_cross_entropy_with_logits(
                risk, target[i]
            )
            logloss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0, error_if_nonfinite=True
            )
            opt.step()
            total += logloss.detach() * len(i)
            steps += 1
            seen += len(i)
        assert seen == len(ix)
        records.append(
            dict(
                rows=seen,
                steps=steps,
                loss=total.item() / seen,
                shuffled_order=c.digest(training["items"][seq].astype("<i8").tobytes()),
            )
        )
        print(mode, epoch, records[-1]["loss"], flush=True)
    model.eval().requires_grad_(False)
    blob = save({k: v.cpu().contiguous() for k, v in model.state_dict().items()})
    fresh = recover(blob, device)
    assert all(
        torch.equal(t, fresh.state_dict()[k]) for k, t in model.state_dict().items()
    )
    raw = classify(bank, indices, fresh, mode)
    return blob, raw, dict(parameters=n, initial=initial, epochs=records)


@torch.no_grad()
def classify(bank, indices, model, mode):
    out = []
    for i in indices.split(BATCH):
        v = bank.get(i)
        out.append(eye.pool(model(v), v.width, mode))
    logits = torch.cat(out)
    assert torch.isfinite(logits).all()
    return logits.cpu().double().numpy()


def calibrate(held, table, scores):
    idx = np.flatnonzero(held & (table[:, 3] > 0))
    y = table[idx, 4].astype(float)
    U = np.array(
        [
            eye.features(float(p), int(n), int(q), int(r))
            for _, r, p, _, _, q, n, _ in table[idx]
        ]
    )
    models = {}
    costs = {}
    for k in ("strength", *s.ARMS):
        x = U if k == "strength" else np.column_stack((U, scores[k][idx]))
        models[k], costs[k] = fit(x, y)
    return models, dict(
        proposed=len(idx), correct=int(y.sum()), total=int(held.sum()), fit=costs
    )


def ledger(training, bank, rev, table, scores):
    counts = bank.lengths.cpu().numpy()[rev]
    for i, (a, w, p, proposed, correct, q, n, negative) in enumerate(table):
        yield dict(
            id=int(training["items"][i]),
            group=int(training["group"][i]),
            calibration=bool(training["reserved"][i]),
            negative=bool(negative),
            start=int(a),
            width=int(w),
            peak=float(p),
            proposed=bool(proposed),
            match=bool(correct),
            n=int(n),
            q=int(q),
            phrases=int(counts[i]),
            scores={k: float(v[i]) for k, v in scores.items()},
        )


def main(pin):
    t, b = s.begin(
        "fit",
        c.check(s.path("render"), pin),
        s.R / "source.py",
        s.R / "train.py",
        s.EYE,
        s.GP / "readers.py",
        "research/visual_support/course.py",
        "research/visual_support/read.py",
        "research/reading_transfer/batches.py",
        *readers.resources("lines"),
        c.check(course.SUMMARY, s.COURSE),
        gpu=True,
    )
    drawn = s.read("render", pin)
    assert drawn["verified"]
    src = s.read("source", drawn["source"])
    with np.load(s.file(src, source.TRAIN), allow_pickle=False) as arr:
        training = dict(arr)
    assert len(training["items"]) == 43934
    board = s.energy.energy()
    st = perf_counter()
    core, lines = vision.native("cuda:0", False)
    info = readers.ledger(lines)
    assert info["parameters"] == 32165390
    bank, table, rev = scan(core.system.attention, training)
    torch.cuda.synchronize()
    extraction = perf_counter() - st
    states = {}
    scores = {}
    records = {}
    for k in s.ARMS:
        now = perf_counter()
        states[k], scores[k], records[k] = train(bank, rev, training, k)
        records[k]["seconds"] = perf_counter() - now
    a, y = records.values()
    assert a["parameters"] == y["parameters"] and a["initial"] == y["initial"]
    assert [e["shuffled_order"] for e in a["epochs"]] == [
        e["shuffled_order"] for e in y["epochs"]
    ]
    models, details = calibrate(training["reserved"], table, scores)
    files = {
        name(k): c.install(s.W / name(k), lambda f: f.write(blob))
        for k, blob in states.items()
    }
    files[RECORDS] = c.rows(s.W / RECORDS, ledger(training, bank, rev, table, scores))
    s.finish(
        "fit",
        t,
        b,
        board=board,
        files=files,
        reader=info,
        render=pin,
        source=drawn["source"],
        extraction=extraction,
        observations=len(rev),
        groups=len(bank.signals.width),
        marks=int(bank.signals.width.sum()),
        arms=records,
        calibration=models,
        comparison=details,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
