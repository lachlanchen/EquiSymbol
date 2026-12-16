"""Compare a real multi-answer update with explicit sums, then discard the update."""

from __future__ import annotations

import gc
from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol import quotation as qr
from radial import stream_written_page as page
from research.glyph_law import inputs as src
from research.glyph_law.quotation import data as d, objective as core, prepare
from research.glyph_law.fit import joules
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import sha, write


def public_path(evidence, book, writer):
    with np.load(d.MATERIAL, allow_pickle=False) as docs:
        bank = prepare.Pool().restore(docs["dictionary"], evidence["pictures_sha256"])
    checks = []
    for i in (0, 1, 2, len(book.rows) - 1):
        offset, n, k, count = map(int, book.rows[i])
        labels = book.encoded[offset : offset + n].cpu().tolist()
        positions = tuple(bank[x] if x >= 0 else -x for x in labels)
        original = page.Page(positions)
        begin = original.roles.index(page.SOURCE) + 1
        a, b = map(int, book.targets[k])
        x = qr.Quotation(
            page.Folio(positions[2 : begin - 2]),
            page.Folio(positions[begin:-2]),
            page.Folio(positions[a : b + 1]),
        )
        ready, indices = x.compile()
        assert ready == original and np.array_equal(np.asarray(indices), book.targets[k : k + count])
        fresh = page.observe(writer.camera, [ready], writer.device)
        px, roles, groups = book.view(fresh.roles.size(1), (i,))
        assert torch.equal(fresh.roles, roles) and groups.valid.sum().item() == count
        drift = (fresh.pixels - px).abs().amax((0, 1))
        assert drift[128:].max() == 0 and drift[:128].max() < 0.001
        checks.append(dict(index=i, length=n, aliases=count, vision_max=float(drift.max())))
    return checks


def independent(model, book):
    # One genuine page with multiple occurrences, plus a single-match target.
    ids = (0, int(np.flatnonzero(book.rows[:, 3] >= 2)[0]))
    width = 4 * ((max(int(book.rows[i, 1]) for i in ids) + 3) // 4)
    memory, h, indices = book.before(model, (width, ids))
    names = qr.address_parameters(model)
    params = tuple(names.values())
    logs = qr.score(model, memory, h, indices)
    native = torch.autograd.grad(-logs.sum(), params)
    first, last = model.slots(memory.visible).chunk(2, -1)
    mem = memory._replace(start=first, end=last)
    start = model.starts(mem, h)[:, 0].double().log_softmax(-1)
    brute = []
    for row, i in enumerate(ids):
        _, _, k, count = book.rows[i]
        table = torch.tensor(book.targets[k : k + count], dtype=torch.long, device=h.device)
        lo, hi = table.unbind(1)
        tiled = lo[None, :].expand(len(ids), -1)
        # Enumerate legal endpoints independently. In the other row the
        # dummy query stays in the memory bounds, and its result is discarded.
        end = model.stops(mem, h.expand(-1, len(lo), -1), tiled)[row].double()
        z = []
        for j, (a, b) in enumerate(table.tolist()):
            right = int(mem.last[row, a])
            v = start[row, a] + end[j, b] - end[j, a : right + 1].logsumexp(0)
            z.append(v.exp())
        brute.append(torch.stack(z).sum().log())
    exact = torch.stack(brute)
    grads = torch.autograd.grad(-exact.sum(), params)
    errors = []
    for key, x, y in zip(names, native, grads, strict=True):
        diff = float((x - y).abs().max())
        relative = float((x - y).norm() / y.norm().clamp_min(1e-8))
        if diff > 1e-5 and relative > 2e-4:
            raise ArithmeticError(key, diff, relative)
        errors.append(dict(name=key, absolute=diff, relative=relative))
    error = float((exact.detach() - logs.detach()).abs().max())
    assert error < 1e-4
    return dict(examples=ids, counts=indices.valid.sum(1).tolist(), nll_max=error, gradients=errors)


def trial(owner, material, start):
    opening = energy(owner.gpus)
    evidence = core.material(owner, material)
    if core.TRIAL.exists():
        raise FileExistsError(core.TRIAL)
    torch.manual_seed(core.SEED)
    writer = core.decode(owner.device)
    base = src.state(writer.model)
    frozen = core.frozen_state(writer)
    book = core.Packed(evidence, writer)
    receipt = public_path(evidence, book, writer)
    params = qr.freeze(writer.model)
    original = qr.export(writer.model, d.PARENT)
    check = independent(writer.model, book)
    hard = book.hard()
    observed = {}
    torch.cuda.synchronize()
    for arm in d.ARMS:
        run = core.Learner(writer, book, arm)
        for i in hard[arm]:
            values = run.update(i)
            assert torch.isfinite(values).all()
        torch.cuda.synchronize()
        sample = np.linspace(0, len(run.plan) - 1, 48, dtype=int).tolist()
        tick = perf_counter()
        costs = torch.stack([run.update(k) for k in sample])
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        assert torch.isfinite(costs).all() and all(p.grad is not None for p in params.values())
        assert src.state(writer.model) != base and core.frozen_state(writer) == frozen
        observed[arm] = dict(
            hard=hard[arm],
            steps=sample,
            seconds=elapsed,
            seconds_estimate=elapsed / len(sample) * len(run.plan),
            sizes=run.sizes,
            changed_state=src.state_hash(writer.model),
        )
        writer.model.zero_grad(set_to_none=True)
        del run
        qr.restore(writer.model, d.PARENT, original, core.sha256(original).hexdigest())
        assert src.state(writer.model) == base
        print("reset", arm, round(observed[arm]["seconds_estimate"], 2), flush=True)
    plans = book.plans
    table = book.witness
    del writer, params, book
    gc.collect()
    torch.cuda.empty_cache()
    restored = core.decode(owner.device)
    assert src.state(restored.model) == base and core.frozen_state(restored) == frozen
    end = energy(owner.gpus)
    record = dict(
        source=material,
        parent=d.PARENT,
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        preflight=sha(__file__),
        code=core.pins(),
        fit_code=sha(core.FIT),
        state=base,
        frozen=frozen,
        features=table,
        public_replay=receipt,
        gradient=check,
        plan=plans,
        runs=observed,
        opening=opening,
        closing=end,
        board_joules=joules(opening, end),
        cost=core.finish(start, 1800),
    )
    record["qualified"] = all(
        test["seconds_estimate"] + record["cost"]["wall_seconds"] < 3600 for test in observed.values()
    )
    write(core.TRIAL, record)
    print("terminal", sha(core.TRIAL), "qualified", record["qualified"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python -m research.glyph_law.quotation.trial MATERIAL_SHA256")
    start = perf_counter()
    with job(0.78) as run:
        trial(run, sys.argv[1], start)
