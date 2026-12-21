"""Fit matched visual refinements to one immutable stream of language observations."""

from __future__ import annotations

import math
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import save, load_file
from research.stream_runtime import job
from research.visual_phrases.learning import Course
from research.evidence_geometry.learning import LANGUAGE
from research.reading_transfer import interaction
from research.follow_ink import machine
from equisymbol.run_prior import Prior
from equisymbol import interval_fibres as m
from . import study as s
from .study import c


def signature(net):
    # Hash only learned state. No file format metadata or random serializer order.
    from hashlib import sha256

    h = sha256()
    for name, v in sorted(net.state_dict().items()):
        x = v.detach().cpu().contiguous().numpy()
        h.update(repr((name, str(x.dtype), x.shape)).encode())
        h.update(x)
    return h.hexdigest()


def optimizer(net):
    return torch.optim.AdamW(
        net.parameters(), lr=0.00025, weight_decay=0.01, fused=True
    )


def rate(i, total):
    if i < 512:
        return 0.00025 * (i + 1) / 512
    return 0.00025 * (0.55 + 0.45 * math.cos(math.pi * (i + 1 - 512) / (total - 512)))


def loss(batch, scores, weight):
    f, gold, n = batch
    nll, binding, delta = interaction.losses(scores, f.sizes, gold, n)
    paired = weight[: 2 * n].view(n, 2).mean(-1)
    total = (nll * weight).mean() + 0.25 * (paired * binding).sum() / max(1, n)
    local = scores.argmax(-1) - m.W * f.sizes[:, 0]
    correct = ((gold == local[:, None]) & (gold >= 0)).any(1)
    return total, [
        correct.sum(),
        correct[: 2 * n].view(n, 2).all(1).sum(),
        (delta > 0).sum(),
        nll.sum(),
        binding.sum(),
    ]


def context(p, f):
    # Leave the pretrained branch outside autocast and preserve its explicit
    # single-precision reductions. Learned residuals are trainable.
    reading = p(f.words)
    return m.bands(f), reading


def step(index, course, p, branches, opts, lang, extra=False):
    batch = course[index]
    f, labels, pairs = batch
    ids = torch.as_tensor(
        course.plan[index].ids, device=p.qa.weight.device, dtype=torch.long
    )
    weight = lang[course.rows.index_select(0, ids)[:, 0]]
    data = context(p, f)
    aggregate = []
    for i, (net, opt) in enumerate(zip(branches, opts, strict=True)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(index, course.length)
        torch.cuda.manual_seed(s.SEED + 1 + index)
        with torch.autocast("cuda", torch.bfloat16):
            result = net(f, *data)
        if extra:
            if i == 0:
                both = tuple(v.detach().clone() for v in result)
            else:
                for u, v in zip(result, both, strict=True):
                    # The two nets are still identical for the first update.
                    torch.testing.assert_close(u.detach(), v, atol=0.01, rtol=0.001)
        scores = result[i]
        total, metrics = loss(batch, scores, weight)
        del result
        total.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        torch._assert_async(
            torch.isfinite(total) & torch.isfinite(g), "Invalid loss or gradient"
        )
        opt.step()
        aggregate.extend((total.detach(), g, *(v.detach() for v in metrics)))
    with torch.no_grad():
        return torch.stack(
            [*aggregate, (weight == 2).sum(), f.sizes.sum(), (f.words != 1).sum()]
        ).double()


def summarize(rows):
    n = len(rows)
    x = torch.stack(rows).cpu().numpy()
    assert np.isfinite(x).all()
    z = x.sum(0)
    result = {}
    for i, k in enumerate(m.MODES):
        loss, norm, hit, pairs, assign, nll, pair = z[i * 7 : i * 7 + 7]
        result[k] = dict(
            mean_loss=loss / n,
            mean_gradient=norm / n,
            located=int(hit),
            both=int(pairs),
            assigned=int(assign),
            nll=nll,
            binding=pair,
        )
    return result | dict(double=int(z[-3]), cells=int(z[-2]), runs=int(z[-1]), steps=n)


@torch.no_grad()
def conservation(f, net, prior):
    g, w = context(prior, f)
    with torch.autocast("cuda", torch.bfloat16):
        a, b = net.terms(f, g, w)
    y, z = m.lift(a, b, g)
    # Classify every admissible interval independently by explicit physical
    # endpoint owners. The first training row is sufficient for this recount.
    q, k = (int(x) for x in f.sizes[0])
    unit = f.marks[0].cpu().numpy() & 1023
    i, j = np.nonzero(
        np.triu(np.ones((k, k), bool)) & np.tril(np.ones((k, k), bool), 95)
    )
    ii, jj = unit[q + i].astype(np.int64), unit[q + j].astype(np.int64)
    assert (jj >= ii).all() and (jj - ii < 96).all()
    addr = (q + i) * 96 + j - i
    assert np.array_equal(np.nonzero(np.isfinite(y[0].cpu().numpy()))[0], addr)
    distinct, ix = np.unique(ii * 96 + (jj - ii), return_inverse=True)
    ix = ix.ravel()

    def distribution(x):
        w = np.exp(x - x.max())
        return w / w.sum()

    pair = a[0].double().cpu().numpy()[distinct]
    local = b[0].double().cpu().numpy()[addr]
    expected = distribution(pair)
    peak = np.full(len(distinct), -np.inf)
    np.maximum.at(peak, ix, local)
    rel = np.exp(local - peak[ix])
    fine = rel / np.bincount(ix, rel)[ix] * expected[ix]
    joint = distribution(pair[ix] + local)
    new = y[0].softmax(0).cpu().numpy()[addr]
    old = z[0].softmax(0).cpu().numpy()[addr]
    moves = np.bincount(ix, old)
    largest = float(
        max(
            np.max(abs(new - fine)),
            np.max(abs(old - joint)),
            np.max(abs(np.bincount(ix, new) - expected)),
        )
    )
    assert largest < 0.0001 and np.isfinite(largest)
    return dict(
        pairs=len(pair),
        locations=len(local),
        max_error=largest,
        flat_tv=float(abs(moves - expected).sum() / 2),
    )


def select(course):
    packs = course.plan[: course.length]
    return list(
        dict.fromkeys(
            [
                0,
                max(
                    range(len(packs)), key=lambda i: packs[i].tokens * len(packs[i].ids)
                ),
                max(
                    range(len(packs)), key=lambda i: packs[i].width * len(packs[i].ids)
                ),
                max(range(len(packs)), key=lambda i: packs[i].tokens),
                max(range(len(packs)), key=lambda i: packs[i].pairs),
                course.length - 1,
            ]
        )
    )


@torch.no_grad()
def export(net, name, receipt, f, prior):
    from safetensors.torch import load

    serialized = save(
        {k: w.detach().cpu().contiguous() for k, w in net.state_dict().items()}
    )
    net.eval()
    if receipt:
        path = s.W / (name + ".safetensors")
        pin = c.install(path, lambda out: out.write(serialized))
        weights = load_file(str(path))
    else:
        pin = None
        weights = load(serialized)
    restored = m.CutReader()
    restored.load_state_dict(weights, strict=True)
    restored.to(f.words.device).eval()
    identity = signature(net)
    assert identity == signature(restored)
    data = context(prior, f)
    with torch.autocast("cuda", torch.bfloat16):
        outputs = net(f, *data)
        reload = restored(f, *data)
    for a, b in zip(outputs, reload, strict=True):
        assert torch.equal(a.argmax(1), b.argmax(1))
        torch.testing.assert_close(a, b, rtol=0.0001, atol=0.0001)
    return dict(
        signature=identity,
        sha256=pin,
        bytes=len(serialized),
        verified=len(f.words),
        scale=net.scale.tolist(),
        gradients=sum(p.numel() for p in net.parameters() if p.grad is not None),
    )


def run(mode, transfer, trial=None):
    from copy import deepcopy

    assert mode in ("fit", "trial") and (mode == "fit") == bool(trial)
    t = s.start(mode)
    ref, b = s.read("transfer", transfer)
    if trial:
        old, b = s.read("trial", trial)
        assert (
            b[str(s.path("transfer"))] == transfer and old["reset"] and old["complete"]
        )
    full = mode == "fit"
    b.update(
        s.bind(
            s.R / "train.py",
            "research/stream_runtime.py",
            "research/follow_ink/machine.py",
        )
    )
    with job(0.94) as owner:
        assert owner.gpus == (0,)
        start = machine.sample(0)
        p = Prior.load(s.STOCK / "embedding.npy", device=owner.device)
        assert not any(v.requires_grad for v in p.parameters())
        assert sum(x.numel() for x in p.parameters()) == ref["projected"]
        torch.manual_seed(s.SEED)
        one = m.CutReader().to(owner.device)
        nets = [one, deepcopy(one)]
        initial = signature(one)
        assert signature(nets[1]) == initial
        if full:
            assert initial == old["initial"]
        trainable = sum(v.numel() for v in one.parameters())
        opts = [optimizer(net) for net in nets]
        lang = torch.tensor(LANGUAGE, device=owner.device)
        ds = Course(s.INITIAL, owner.device)
        assert ds.roster["orders"][0] == ref["order"] and ds.length == ref["steps"]
        picks = select(ds)
        assert (
            max(len(ds.plan[i].ids) * ds.plan[i].tokens for i in picks)
            == ref["maximum_tokens"]
        )
        assert max(ds.plan[i].pairs for i in picks) > 0
        print(
            "reset shapes", picks, "trainable per law", trainable, initial, flush=True
        )
        order = range(ds.length) if full else picks
        steps, logs, tests = [], [], {}
        count = pair = 0
        torch.cuda.synchronize()
        launch = perf_counter()
        for j, i in enumerate(order):
            pack = ds.plan[i]
            if not full:
                tests[str(i)] = conservation(ds[i][0], one.eval(), p)
            one.train()
            r = step(i, ds, p, nets, opts, lang, extra=j == 0)
            steps.append(r)
            count += len(pack.ids)
            pair += pack.pairs
            if (
                (j + 1) % 500 == 0
                or j + 1 == len(order)
                or not full
                or j + 1 in (10, 100)
            ):
                v = summarize(steps[-min(j + 1, 500) :])
                elapsed = perf_counter() - launch
                logs.append(
                    dict(completed=j + 1, questions=count, seconds=elapsed, recent=v)
                )
                print(
                    mode,
                    j + 1,
                    count,
                    round(elapsed, 2),
                    *[round(v[k]["mean_loss"], 5) for k in m.MODES],
                    flush=True,
                )
        totals = summarize(steps)
        if full:
            assert (
                totals["cells"] == ds.roster["glyphs"] and totals["runs"] == ref["runs"]
            )
            assert count == ref["samples"] and pair == ref["pairs"]
        else:
            assert len(picks) >= 3 and count > 0 and pair > 0
        assert all(
            int(st["step"].item()) == len(order)
            for opt in opts
            for st in opt.state.values()
        )
        assert all(
            len(opt.state) == len(list(net.parameters()))
            for opt, net in zip(opts, nets, strict=True)
        )
        files = {}
        for k, net in zip(m.MODES, nets, strict=True):
            files[k] = export(net, k, full, ds[picks[0]][0], p)
            assert (
                files[k]["signature"] != initial and files[k]["gradients"] == trainable
            )
        assert files["conserve"]["signature"] != files["flat"]["signature"]
        torch.cuda.synchronize()
        gpu = owner.usage()
        end = machine.sample(0)
    s.save(
        mode,
        t,
        b,
        complete=True,
        reset=not full,
        seed=s.SEED,
        questions=count,
        pairs=pair,
        steps=len(steps),
        total_steps=ds.length,
        order=ref["order"],
        tests=tests,
        sample=picks,
        initial=initial,
        trainable_per_law=trainable,
        fixed=ref["projected"],
        files=files,
        totals=totals,
        seconds=elapsed,
        updates=logs,
        board=[start, end],
        joules=machine.consumed(start, end),
        gpu=gpu,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
