"""Reset real edge updates, measure causality and compare the uncached teacher."""

from __future__ import annotations

from time import perf_counter
import sys
import gc

import numpy as np
import torch

from equisymbol import lessons
from radial import stream_written_page as native
from radial import stream_visible_reply as pen
from radial.stream_visible_steps import fresh
from research.glyph_law.agreement import material as m, objective as o, sampler as s
from research.glyph_law import engine as e, inputs as src
from research.glyph_law.fit import joules
from research.stream_legend import write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy


def data(owner, pin):
    e.admit(owner)
    original = e.sched.stages()[0]
    assert len(original.batch) == 45147
    pages = o.Practice(pin, owner.device)
    return e.Batches.open(original, owner.device), pages


def geometry(batches, pages):
    schedule = batches.plan.subset(pages.replay)
    hard = src.stressful(schedule)
    # Independently sum original active labels per half and verify old image labels.
    counts = np.zeros(4, dtype=np.int64)
    for i, k in enumerate(pages.replay):
        _, y = batches.archive.pack(batches.plan, k, i % 2)
        events = y[:, :, 0]
        mask = events == pen.DRAW
        labels = batches.labels[y[:, :, 1][mask]]
        n = int(np.count_nonzero(events != pen.IGNORE))
        assert n > 0 and np.all(labels >= 0)
        counts += np.array([len(y), n, len(labels), int(np.sum((events != pen.IGNORE).sum(-1) == 0))])
    n = int((pages.y != 0).sum()) * 2
    assert n + len(pages.y) * 2 == pages.data["counts"]["decisions"]
    return dict(
        extremes=hard,
        updates=len(pages.order),
        examples=len(pages.y) * 2,
        draws=n,
        active=n + len(pages.y) * 2,
        replay_rows=int(counts[0]),
        prior=int(counts[1]),
        prior_draw=int(counts[2]),
        empty_lanes=int(counts[3]),
    )


@torch.no_grad()
def check(net, pages):
    device = pages.device
    a = net.student.eval()
    rec = native.Writer(pages.eye, a)
    truth = lessons.VisualLoss(rec)
    rows = []
    for k in (0, s.STEPS - 1):
        ids = pages.order[k, :8]
        b = o.block(
            pages.q[ids].reshape(-1, m.LIMIT),
            pages.y[ids].repeat(2, axis=0),
            pages.views,
            pages.targets,
            pages.ink,
        )
        cases = tuple(pages.fixed(k, 8))
        programs = [lessons._targets(c, truth.index) for c in cases]
        px, roles, history = lessons._measure(pages.eye, [c.page for c in cases], programs, device)
        assert torch.equal(roles, b.roles) and len(cases) == 16
        assert all(torch.equal(x, y) for x, y in zip(history, b.history, strict=True))
        assert torch.equal(
            pages.shapes.pack(
                [[native.read_bytes(g) for g in c.answer.visual.cells] for c in cases],
                s.LIMIT,
                device=device,
            ),
            b.labels,
        )
        drift = (px - b.pixels).abs().amax((0, 1))
        assert drift[128:].max() == 0 and drift[:128].max() < 0.001
        reference = truth(cases)
        # Separate caching effects from the geometry and likelihood formula.
        cached = b.pixels
        b.pixels = px
        v, p, slot_loss = o.practice_loss(net, b, "first")
        plain = float((v + p - reference.nll).abs())
        torch.testing.assert_close(v + p, reference.nll, rtol=2e-5, atol=1e-4)
        assert b.count == reference.actions and b.marks == reference.marks
        b.pixels = cached
        v, p, _ = o.practice_loss(net, b, "first")
        original = float((v + p - reference.nll).abs())
        membrane = a.encode(b.pixels, b.roles)
        h, _ = a.decode(membrane, b.history)
        ink = b.history.ink.clone()
        ink[:, 1:] = 1 - ink[:, 1:]
        shifted = pen.Canvas(ink, b.history.event, b.history.width)
        changed, _ = a.decode(membrane, shifted)
        diff = float((h[:, 0] - changed[:, 0]).abs().max())
        assert diff == 0 and (changed[:, 1:] != h[:, 1:]).any()
        # Remove every future action. Shapes differ, so preserve numerical drift.
        start, _ = a.decode(membrane, fresh(len(cases), device))
        pref = float((h[:, 0] - start[:, 0]).abs().max())
        assert pref < 0.002
        aux = net.edge.logits(h, mode="first")
        assert torch.equal(aux, net.edge.logits(changed, mode="last"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mem = a.encode(b.pixels, b.roles)
            x, _ = a.decode(mem, b.history)
            y, _ = a.decode(mem, shifted)
        reduced = float((x[:, 0] - y[:, 0]).abs().max())
        assert reduced == 0
        rows.append(
            dict(
                k=k,
                examples=len(cases),
                strokes=b.marks,
                decisions=b.count,
                vision_max=float(drift.max()),
                teacher_nats=float(reference.nll),
                teacher_difference=plain,
                cached_difference=original,
                slot_loss=float(slot_loss),
                later_changed=int((h[:, 1:] != changed[:, 1:]).sum()),
                first_drift=diff,
                first_no_history=pref,
                first_drift_bfloat16=reduced,
            )
        )
    a.train()
    return rows


def main(owner, pin, now):
    begin = energy(owner.gpus)
    if o.PROBE.exists():
        raise FileExistsError(o.PROBE)
    bindings = o.pins()
    archive, pages = data(owner, pin)
    design = geometry(archive, pages)
    sample = np.linspace(0, s.STEPS - 1, 96, dtype=int).tolist()
    observe = {}
    for a in m.ARMS:
        gc.collect()
        torch.cuda.empty_cache()
        run = o.Trainer(archive, pages, a)
        if a == m.ARMS[0]:
            initial = src.state(run.net.student)
            zero = src.state_hash(run.net.edge)
            causal = check(run.net, pages)
        assert src.state_hash(run.net.edge) == zero and src.state(run.net.student) == initial
        for k in sorted(set(design["extremes"].values())):
            run.update(k)
        torch.cuda.synchronize()
        tick = perf_counter()
        for k in sample:
            run.update(k)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        assert all(p.grad is not None and torch.isfinite(p).all() for p in run.net.parameters())
        trained = src.state_hash(run.net.student)
        assert trained != initial["state"] and src.state_hash(run.net.edge) != zero
        observe[a] = dict(
            changed=trained,
            seconds=elapsed,
            estimate=elapsed * s.STEPS / len(sample),
            usage=e.limits(now, 2100),
        )
        print("trial", a, round(elapsed, 2), round(observe[a]["estimate"], 2), flush=True)
        del run
    gc.collect()
    torch.cuda.empty_cache()
    restored = o.read_model(owner.device)
    assert src.state(restored.student) == initial and src.state_hash(restored.edge) == zero
    assert bindings == o.pins()
    finish = energy(owner.gpus)
    cost = e.limits(now, 2100)
    passed = all(d["estimate"] + cost["wall_seconds"] < 5400 for d in observe.values())
    write(
        o.PROBE,
        dict(
            protocol=m.PROTOCOL,
            bindings=bindings,
            material=pin,
            initial=initial,
            edge=zero,
            reset=True,
            qualified=passed,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            design=design,
            observations=observe,
            causal=causal,
            indices=sample,
            opening=begin,
            closing=finish,
            board_joules=joules(begin, finish),
            cost=cost,
        ),
    )
    print("terminal", sha(o.PROBE), "qualified", passed, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply material seal")
    start = perf_counter()
    with job(0.78) as owner:
        main(owner, sys.argv[1], start)
