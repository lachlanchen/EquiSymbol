"""Verify long-window likelihood gradients and actual ownership before training."""

import math
import sys
import time

import numpy as np
import torch
from equisymbol.reading_on import filter as law

from . import accelerator, learning as l, reference, study as s


def verify_scan(allowed, width):
    n, size, steps = 2, 155, 193
    torch.manual_seed(7000 + width)
    x = torch.randint(1, size, (n, width), device="cuda")
    x[:, width // 3] = 0
    x[0, -9:] = 0
    y = torch.randint(1, size, (n, steps), device="cuda")
    y[:, -1] = 0
    x[1, :7] = torch.tensor([1, 3, 1, 3, 1, 3, 4], device="cuda")
    y[:, :5] = torch.tensor([1, 3, 1, 3, 4], device="cuda")
    a = torch.randn(n, steps, size, device="cuda", requires_grad=True)
    b = torch.randn(n, steps, width, device="cuda", requires_grad=True)
    g = torch.randn(n, steps, 2, device="cuda", requires_grad=True)

    def run(precise):
        logits, points, mix = law.proposal(
            a, b.masked_fill((x == 0)[:, None], -torch.inf), g, allowed
        )
        literal = logits.gather(2, y[:, :, None]).squeeze(2)
        if precise:
            nxt = x != 0
            nxt[:, 0] = False
            t = reference.teacher(
                literal.double(), points.double(), mix.double(), x, y, nxt
            )
        else:
            assert all(z.is_contiguous() for z in (literal, points, mix, x, y))
            t = -law.likelihood(x, y, points, literal, mix).sum(1)
        return t.detach(), tuple(torch.autograd.grad(t.sum(), (a, b, g)))

    got, grad = run(False)
    truth, check = run(True)
    delta = float((got.double() - truth).abs().max())
    largest = max(float((q - p).abs().max()) for q, p in zip(grad, check, strict=True))
    rel = max(
        float((q - p).norm() / q.norm().clamp_min(1e-7))
        for q, p in zip(grad, check, strict=True)
    )
    assert delta < 5e-4 and largest < 1e-4 and rel < 1e-4, (delta, largest, rel)
    return dict(
        continuation=allowed, width=width, nats=delta, gradient=largest, relative=rel
    )


def confirm(lesson, packet, model):
    values, back = lesson.signals(model, packet)
    glyph, signal, y, mask = values
    assert torch.isfinite(signal).all()
    assert all(a.is_contiguous() for a in (glyph, y, mask))
    assert int(mask.sum()) == packet.letters
    assert not y[~mask].any()
    assert not (mask.sum(1) - 1 - y.count_nonzero(dim=1)).any()
    batch = packet.batch
    raw = np.zeros(back.shape, np.int64)
    k = 0
    for i, d in enumerate(batch.documents):
        first, n, _, q, p = map(int, lesson.pages[d])
        place = q + 1
        raw[i, :q] = k * batch.width + 1 + np.arange(q)
        for j in range(first, first + n):
            size, left, right = map(int, lesson.index[j, (1, 3, 4)])
            assert size == q and right > left
            raw[i, place : place + right - left] = (
                k * batch.width + 1 + q + np.arange(left, right)
            )
            place += right - left
            k += 1
        assert place == q + p + 1
    assert k == len(batch.windows) and np.array_equal(raw, back.cpu().numpy())
    assert np.array_equal(glyph.cpu().numpy() > 0, raw > 0)
    assert int((glyph > 0).sum()) == int(lesson.pages[batch.documents, 3:5].sum())
    return values


def main(pin):
    start = accelerator.start("preflight", *l.dependencies(), gpu=True)
    data = s.read("materials", pin)
    assert data["verified"]
    scan = [
        verify_scan(enabled, width)
        for enabled in (False, True)
        for width in (347, 961, 4353)
    ]
    root = l.reader()
    old = root.system.attention.scorer
    optical = l.original.signature(old)
    outcomes = []
    powers = []
    totals = 0.0
    for stage, (key, repeats, rate) in enumerate(l.PROGRAM):
        lesson = l.Selection(data, key)
        plans = [lesson.plan(j + 100 * stage) for j in range(repeats)]
        schedules = [l.fingerprint(plan) for plan in plans]
        plan = plans[0]
        largest = [
            max(plan, key=lambda p: p.width),
            max(plan, key=lambda p: p.length),
            max(plan, key=lambda p: p.width * len(p.row) * p.length),
        ]
        power = []
        for p in largest:
            values = confirm(lesson, p, root)
            power.append([p.width, len(p.row), p.length, int((values[0] > 0).sum())])
        by_arm = []
        torch.cuda.synchronize()
        for carry in (False, True):
            net = l.initial(data, carry)
            original = l.original.signature(net)
            opt = l.optimizer(net)
            first = confirm(lesson, largest[-1], root)
            stats = l.update(net, opt, first, rate, largest[-1].letters)
            assert all(
                t.grad is not None and torch.isfinite(t.grad).all()
                for t in net.parameters()
            )
            assert l.original.signature(net) != original and torch.isfinite(stats).all()
            sample = plan[: min(32, len(plan))]
            torch.cuda.synchronize()
            then = time.monotonic()
            losses = []
            for p in sample:
                batch, _ = lesson.signals(root, p)
                losses.append(l.update(net, opt, batch, rate, p.letters))
            assert torch.isfinite(torch.stack(losses)).all()
            delay = (time.monotonic() - then) / len(sample)
            totals += delay * sum(map(len, plans))
            by_arm.append(
                dict(
                    carry=carry,
                    common=original,
                    parameters=sum(t.numel() for t in net.parameters()),
                    nats=float(stats[0]) / largest[-1].letters,
                    seconds=delay,
                    steps=len(sample) + 1,
                )
            )
            del net, opt, first, batch, losses
        assert (
            by_arm[0]["common"]
            == by_arm[1]["common"]
            == l.original.signature(l.initial(data, False))
        )
        powers.append(power)
        outcomes.append(
            dict(
                phase=key,
                rows=lesson.active,
                drawings=lesson.answer_count,
                epochs=[len(x) for x in plans],
                order=schedules,
                models=by_arm,
            )
        )
        print(key, lesson.active, [len(x) for x in plans], by_arm, flush=True)
        del lesson, plans
    assert optical == l.original.signature(old)
    assert math.isfinite(totals) and totals > 0
    s.finish(
        "preflight",
        start,
        materials=pin,
        passed=True,
        scan=scan,
        geometry=powers,
        reader=optical,
        lessons=outcomes,
        estimated_both=totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
