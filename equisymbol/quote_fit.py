"""Fit a private quotation course, export the changed tensors and reuse their marks."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import math
import random

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from . import long_quotes as law
from . import quote_lessons as learn
from .direct_reader import digest
from .visible_reply import Carrier
from radial.ilm.tokens import lexicon

FORMAT = "EquiSymbol/Quotation/1"
SEED = 30270426


def batches(lessons, seed, passes):
    rng = random.Random(seed)
    for _ in range(passes):
        order = list(range(len(lessons)))
        rng.shuffle(order)

        # Quantized lengths keep near neighbours changing between passes.
        def group(i):
            h, p, t, n, _ = lessons[i].shape
            return h, t // 96, p // 32, n // 256

        order.sort(key=group)
        pack = []
        rows = []
        width = 0
        for idx in order:
            h = lessons[idx].shape[0]
            if h > 32:
                raise ValueError("An example needs too many windows")
            if rows and (len(rows) == 16 or width + h > 32):
                pack.append(rows)
                rows = []
                width = 0
            rows.append(idx)
            width += h
        if rows:
            pack.append(rows)
        rng.shuffle(pack)
        yield from pack


def signature(model):
    h = sha256()
    for k, t in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def trainable(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def optimizer(model, gpu):
    groups = {}
    for k, w in trainable(model).items():
        if k.startswith("base.pick."):
            lr = 0.00012
        elif k.startswith("crossing."):
            lr = 0.0008
        else:
            lr = 0.0004 if model.mode == "small" else 0.000024
        decay = (
            0.01
            if w.ndim > 1 and not k.startswith(("base.sequence", "base.book."))
            else 0.0
        )
        groups.setdefault((lr, decay), []).append(w)
    return torch.optim.AdamW(
        [
            dict(params=g, peak=lr, weight_decay=decay)
            for (lr, decay), g in groups.items()
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=gpu,
    )


def factor(i, total):
    warm = max(1, math.ceil(total * 0.08))
    if i < warm:
        return (i + 1) / warm
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (i + 1 - warm) / (total - warm)))


def update(net, opt, items, table, step, total):
    opt.zero_grad(set_to_none=True)
    f = factor(step, total)
    for g in opt.param_groups:
        g["lr"] = g["peak"] * f
    field, pos, n, spans = learn.batch(items, table)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=table.is_cuda):
        out = net(field, pos, n)
    loss = out.loss(spans)
    loss.mean().backward()
    size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack((loss.detach().sum(), loss.detach().amax(), size))


def steps(samples, seed, passes):
    order = list(batches(samples, seed, passes))
    counts = np.bincount([int(i) for r in order for i in r], minlength=len(samples))
    if len(order) == 0 or not np.all(counts == passes):
        raise ArithmeticError("Invalid training allocation")
    return order, sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()


def setup(parent, mode, seed, device):
    if mode not in ("small", "full"):
        raise ValueError("Choose a fitted reader")
    torch.manual_seed(seed)
    net = law.Reader(parent, mode)
    initial = signature(net)
    params = trainable(net)
    info = dict(
        initial=initial,
        net=sum(t.numel() for t in net.parameters()),
        trainable=sum(t.numel() for t in params.values()),
        tensors=len(params),
    )
    net = net.train().to(device)
    return net, optimizer(net, torch.device(device).type == "cuda"), info


def load_updates(parent, file, expected, mode, device="cpu"):
    if mode not in ("small", "full") or digest(Path(file)) != expected:
        raise ValueError("Check the course weights")
    net = law.Reader(parent, mode)
    learned = trainable(net)
    updates = load_file(str(file))
    if set(updates) != set(learned):
        raise ValueError("Mismatched learned tensors")
    with torch.no_grad():
        for k, t in learned.items():
            value = updates[k]
            if (
                t.shape != value.shape
                or t.dtype != value.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Invalid parameter " + k)
            t.copy_(value)
    return net.eval().to(device)


def restore(parent, folder, expected, device="cpu"):
    path = Path(folder)
    meta = path / "fit.json"
    if digest(meta) != expected:
        raise ValueError("Check the quotation release")
    info = json.loads(meta.read_bytes())
    if info["format"] != FORMAT or info["parent"] != learn.SOURCE_SHA:
        raise ValueError("Wrong source model")
    net = load_updates(
        parent, path / "update.safetensors", info["weights"], info["mode"]
    )
    if signature(net) != info["terminal"]:
        raise ValueError("Different final parameters")
    folded = net.merge()
    if not all(torch.isfinite(v).all() for v in folded.parameters()):
        raise ArithmeticError("Bad merged weights")
    return folded.to(device)


@torch.inference_mode()
def test_merge(restored, samples, palette):
    f, p, n, _ = learn.batch(samples, torch.from_numpy(palette))
    old = restored(f, p, n)
    before = old.best()
    new = restored.merge()(f, p, n)
    after = new.best()
    # The reloaded merged state is the inference model. Floating additions
    # need not be bit-identical after merging two low-rank projections.
    drift = (before.log_mass - after.log_mass).abs().max()
    err = (old.log_total() - new.log_total()).abs().max()
    if not torch.isfinite(drift + err) or float(max(err, drift)) > 0.005:
        raise ArithmeticError("Check the update merge")
    return dict(
        examples=len(samples),
        partition=float(err),
        mass_log=float(drift),
        matched=int(
            ((before.start == after.start) & (before.stop == after.stop)).sum()
        ),
    )


def exercise(samples, net, opt, table, order):
    # Unknown users may supply a course with no short answers, or no long
    # answers. Probe the largest padded training window load, too.
    def size(g):
        return sum(samples[i].shape[0] for i in g) * max(
            samples[i].shape[1] ** 2 for i in g
        )

    probes = []
    idx = max(range(len(order)), key=lambda i: size(order[i]))
    last = max(range(len(samples)), key=lambda i: len(samples[i].own))
    chosen = [order[0], order[idx], [last]]
    for plan in chosen:
        values = update(net, opt, [samples[k] for k in plan], table, 0, 1)
        if not torch.isfinite(values).all():
            raise ArithmeticError("Preflight failed")
        probes.append(
            dict(n=len(plan), loss=float(values[0]) / len(plan), norm=float(values[-1]))
        )
    return probes


def fit(
    parent, data, output, *, mode="small", device="cpu", passes=3, seed=SEED, guard=None
):
    samples, palette = data
    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    if passes < 1 or passes > 100:
        raise ValueError("Use 1 to 100 passes")
    order, order_id = steps(samples, seed, passes)
    model, opt, details = setup(parent, mode, seed, device)
    table = torch.from_numpy(palette).to(device)
    if guard is not None:
        if guard["setup"] != details or guard["order"] != order_id:
            raise ValueError("Different preflight")
    else:
        exercise(samples, model, opt, table, order)
        del model, opt
        model, opt, initial = setup(parent, mode, seed, device)
        if initial != details:
            raise ArithmeticError("Reinitialisation failed")
    target.mkdir(mode=0o700)
    stats = torch.empty(len(order), 3, device=device, dtype=torch.float64)
    if table.is_cuda:
        torch.cuda.synchronize()
    start = perf_counter()
    for i, refs in enumerate(order):
        stats[i] = update(model, opt, [samples[j] for j in refs], table, i, len(order))
        if not i or (i + 1) % 200 == 0 or i + 1 == len(order):
            window = stats[max(0, i - 199) : i + 1]
            if not torch.isfinite(window).all():
                raise ArithmeticError("Nonfinite training step")
            print(
                mode,
                i + 1,
                len(order),
                round(perf_counter() - start, 3),
                round(float(window[:, 1].mean()), 4),
                flush=True,
            )
    updates = stats.cpu().numpy()
    seconds = perf_counter() - start
    if not np.isfinite(updates).all():
        raise ArithmeticError("Nonfinite training data")
    np.save(target / "loss.npy", updates, allow_pickle=False)
    del opt
    model.eval().cpu()
    terminal = signature(model)
    if terminal == details["initial"]:
        raise ArithmeticError("No parameter change")
    weights = target / "update.safetensors"
    save_file(
        {k: w.detach().contiguous() for k, w in trainable(model).items()}, str(weights)
    )
    pin = digest(weights)
    restored = load_updates(parent, weights, pin, mode)
    if signature(restored) != terminal:
        raise ArithmeticError("Incomplete checkpoint")
    probes = test_merge(restored, samples[:4], palette)
    size = len(samples)
    n = len(order) // passes
    if any(
        sum(len(x) for x in order[j * n : (j + 1) * n]) != size for j in range(passes)
    ):
        raise ArithmeticError("Incomplete visit counts")
    info = dict(
        format=FORMAT,
        parent=learn.SOURCE_SHA,
        mode=mode,
        seed=seed,
        steps=len(order),
        order=order_id,
        passes=passes,
        seconds=seconds,
        examples=size,
        mean_nats=[float(u[:, 0].sum() / size) for u in np.split(updates, passes)],
        loss=digest(target / "loss.npy"),
        worst_norm=float(updates[:, 2].max()),
        weights=pin,
        size=weights.stat().st_size,
        setup=details,
        terminal=terminal,
        merge=probes,
    )
    meta = target / "fit.json"
    meta.write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return info, digest(meta)


@dataclass(frozen=True)
class Quote:
    start: int
    stop: int
    probability: float
    source: Carrier
    answer: Carrier
    boxes: list | None


def choose(view, law_out, limited=False):
    best = law_out.best(limited=limited)
    i, j = int(best.start.item()), int(best.stop.item())
    p = float(best.log_mass.exp().item())
    if not (
        0 <= i < j <= len(view.original)
        and (not limited or j - i <= law.INTERVAL)
        and 0 < p <= 1.0001
    ):
        raise ArithmeticError("Invalid predicted range")
    hit = view.quote(i, j, p)
    cells = lexicon()
    return Quote(
        i,
        j,
        p,
        Carrier.make(cells, hit.evidence),
        Carrier.make(cells, hit.visual),
        view.original.region(i, j),
    )


class Reader:
    """Load a single native course and reuse it across questions."""

    def __init__(self, parent, model):
        self.eye = parent
        self.net = model
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, folder, expected, device="cpu"):
        p = learn.parent()
        net = restore(p, folder, expected, device)
        # At deployment, drop the superseded language network.
        del p.model
        return cls(p, net)

    @torch.inference_mode()
    def ask(self, paper, question):
        with self.eye.lock:
            glyphs, cap = self.eye.question(question)
            view = self.eye.open(paper).observe(glyphs)
            field = learn.visual.tensors(view, self.eye.dictionary, [], self.device)[0]
            loc, n = learn.locations(view, field, self.device)
            result = self.net(field, loc, n)
            return choose(view, result), view, cap
