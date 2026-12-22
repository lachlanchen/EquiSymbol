"""Issue real four-mark answers. No candidate or evaluation target is read here."""

from __future__ import annotations
import sys
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import torch
import numpy as np
from safetensors.torch import load_file
from research.stream_runtime import job
from research.writing_phrases import train as old, free as prior
from research.follow_ink import machine
from equisymbol.visual_dialogue import phrase_writer as p, paired_letters as m
from . import study as s
from .study import c

ROOT = s.W / "free"
ARMS = (*p.METHODS, "same", "other", "post", "base", "opposite")
MEASURES = (
    "saving",
    "max_logit_error",
    "max_log_error",
    "explicit_gap",
    "disagree",
    "certified",
)


def source(pin):
    candidate, b = s.read("fit", pin)
    original, meta, base = s.sources()
    if (
        candidate["material"] != s.INVENTORY
        or candidate["discarded"]
        or candidate["control"] != s.BEFORE
    ):
        raise ValueError("Expected the terminal comparison")
    if (
        candidate["plan"] != original["plan"]
        or candidate["initial"] != original["initial"]
    ):
        raise ValueError("Different starting state or trajectory")
    c.check(old.WEIGHTS, original["weights"])
    c.check(s.MODEL, candidate["weights"])
    bank, prior_pin = s.previous.old.read("material", meta["held"])
    bundle = old.inventory(meta)
    if len(bundle["names"]) != meta["phrases"]:
        raise ValueError("Missing terms")
    return (
        b | base | prior_pin | s.bind(s.R / "free.py", s.previous.D / "free.py"),
        (candidate, original),
        bank,
        bundle,
    )


def model(bundle, paths, device):
    nets = []
    for path, release in zip([s.MODEL, old.WEIGHTS], paths, strict=True):
        net = p.Writer(len(bundle["names"]))
        net.load_state_dict(load_file(path))
        assert (
            old.fingerprint(net) == release["learned"]
            and net.inventory() == release["parameters"]
        )
        nets.append(net.eval().requires_grad_(False).to(device))
    books = old.make_books(bundle, device)
    m.check(books)
    return nets, books


def measure(single, other, mid):
    """Quantify the real-valued calculation at the measured precision."""
    u, v, w = single.double(), other.double(), mid.double()
    pooled = (u + v) * 0.5
    mean_log = (u.log_softmax(-1) + v.log_softmax(-1)) * 0.5
    saving = -torch.logsumexp(mean_log, dim=-1)
    epsilon = (pooled - w).abs().amax(-1)
    drift = (w.log_softmax(-1) - mean_log - saving[:, None]).abs().amax(-1)
    best = pooled.topk(2, dim=1).values
    gap = best[:, 0] - best[:, 1]
    mismatch = pooled.argmax(1) != w.argmax(1)
    robust = gap > 2 * epsilon
    return torch.stack([saving, epsilon, drift, gap, mismatch, robust], dim=-1)


def verify(stats):
    assert stats.ndim == 2 and stats.shape[1] == len(MEASURES)
    assert np.isfinite(stats).all()
    save, eps, err, gap, bad, good = stats.T
    if (save < -1e-10).any() or (err > 2 * eps + 1e-10).any():
        raise ArithmeticError("Computed loss outside the softmax perturbation bound")
    if not np.array_equal(gap > 2 * eps, good) or (good * bad).any():
        raise ValueError("Changed a certified maximum")
    return dict(
        n=len(stats),
        mean_saving=float(save.mean()),
        max_saving=float(save.max()),
        max_logit_error=float(eps.max()),
        max_log_error=float(err.max()),
        min_explicit_gap=float(gap.min()),
        disagree=int(bad.sum()),
        certified=int(good.sum()),
    )


def cache(nets, books, f):
    for net in nets:
        views = tuple(net.eye(book) for book in books)
        yield (
            net,
            (
                m.combine(*views)[f],
                views[f],
                p.Eye(views[f].cells, views[1 - f].phrases),
            ),
        )


def read(triple, book, x):
    net, views = triple
    # The latter two are measurement controls. Serving only needs the first.
    z, a, b = (net(x, book, v) for v in views)
    return (
        p.posterior(z, book),
        book.pool(a.binding.double()),
        book.pool(b.binding.double()),
        measure(a.binding, b.binding, z.binding),
    )


def batch(both, book, x, menu=None):
    d, a, b, stats = read(both[0], book, x)
    post, u, v, archive = read(both[1], book, x)
    keys = [a, b, post.binding, u, v]
    chosen = p.top(d, book)
    direct = torch.stack(
        [chosen[k] for k in p.METHODS] + [book.words[z.argmax(1)] for z in keys], 1
    )
    if menu is None:
        return direct, d.weight, torch.stack((stats, archive), 1)
    y, slots = menu
    prob = p.options(d, y, slots, book.classes)

    def take(z):
        return z.gather(1, slots.clamp_min(0)).masked_fill(slots < 0, -torch.inf)

    return (
        direct,
        d.weight,
        torch.stack([prob[k] for k in p.METHODS] + [take(z) for z in keys], 1),
    )


@torch.inference_mode()
def predict(nets, books, f, field, supplied=None):
    book = books[f]
    views = tuple(cache(nets, books, f))

    def upload(x):
        return torch.as_tensor(x, device=book.device, dtype=torch.long)

    x = upload(field)
    if supplied is not None:
        supplied = tuple(map(upload, supplied))
    accum = []
    for i in range(0, len(x), prior.BATCH):
        span = slice(i, i + prior.BATCH)
        menu = None if supplied is None else (supplied[0][span], supplied[1][span])
        accum.append(batch(views, book, x[span], menu))
    codes, weight, extra = (
        torch.cat(rows, 0).cpu().numpy() for rows in zip(*accum, strict=True)
    )
    assert codes.min() >= 0 and codes.max() < len(book.pixels)
    assert codes.shape == (len(field), len(ARMS), 4) and np.isfinite(weight).all()
    return codes.astype("<u2"), weight, extra


def main(fit):
    t = s.begin("free", True)
    bound, paths, bank, bundle = source(fit)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    costs = {}
    with TemporaryDirectory(dir=s.W) as w, job(0.94) as owner:
        assert owner.gpus == (0,)
        prior.precision()
        start = machine.now()
        nets, books = model(bundle, paths, owner.device)
        restore = machine.now() - start
        folder = Path(w) / "publication"
        folder.mkdir()
        with ZipFile(folder / "ink.zip", "x") as z:
            for split in s.SPLITS:
                fields = prior.field(bank, split)
                for f in (0, 1):
                    label = prior.name(split, f)
                    now = machine.now()
                    marks, weight, details = predict(nets, books, f, fields[f])
                    after = machine.now()
                    results = prior.paint(marks, bundle["alphabet" + str(f)], f, z)
                    np.savez(
                        folder / label,
                        marks=marks,
                        weight=weight,
                        diagnostic=details,
                        **results,
                    )
                    costs[label] = dict(
                        updated=verify(details[:, 0]),
                        old=verify(details[:, 1]),
                        s=after - now,
                        total_s=machine.now() - now,
                    )
                    print(label, costs[label], flush=True)
            distinct = len(z.namelist())
        gpu = owner.usage()
        files = {file.name: c.sha(file) for file in folder.iterdir()}
        folder.rename(ROOT)
    s.save(
        "free",
        t,
        bound,
        fit=fit,
        arms=ARMS,
        diagnostics=MEASURES,
        files=files,
        measurements=costs,
        restore_s=restore,
        members=distinct,
        gpu=gpu,
        bytes=sum(x.stat().st_size for x in ROOT.iterdir()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
