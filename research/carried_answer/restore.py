"""Close the saved terminal state without creating an optimizer or rewriting weights."""

import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from research.answer_address.restore import valid_quote, INTERVAL, Reading
from research.retained_actions import train as rehearse

from . import learning as learn
from . import study as s
from .train import INITIAL, signature, parameters
from .study import c


STOP = "bf7000f24e0d718c0c3ed9a78c82eac06be2f287ac6d2343d8aea804827152e3"


def ledger(lines, steps, info, lessons, files):
    assert files["order.bin"] == info["digest"]
    log = np.load(s.file(dict(files=files), "updates.npy"), allow_pickle=False)
    assert log.dtype == np.float32 and log.shape == (info["batches"], 8)
    store = rehearse.inspect(torch.from_numpy(log))
    visits = [np.zeros(z.n, dtype=np.int32) for z in lessons]
    with s.file(dict(files=files), "order.bin").open("rb") as f:
        for step in steps:
            stamp = step.stamp()
            assert f.read(len(stamp)) == stamp
            visits[step.part][step.batch.documents] += 1
        assert not f.read(1)
    assert all((row == s.EPOCHS).all() for row in visits[4:])
    assert all((row <= 1).all() for row in (visits[0], visits[1], visits[3]))
    assert [int(x.sum()) for x in visits] == info["presented"]
    markers = [line.split() for line in lines if line.startswith("carry ")]
    assert [int(row[1]) for row in markers] == [
        1,
        *range(384, len(steps), 384),
        len(steps),
    ]
    at, elapsed = 0, 0.0
    for name, end, total, wall, bits, norm, kl in markers:
        assert name == "carry" and int(total) == len(steps) and elapsed <= float(wall)
        end = int(end)
        n = sum(len(step.batch.documents) for step in steps[at:end])
        portion = store[at:end]
        assert float(bits) == round(float(portion[:, 0].sum()) / n, 5)
        assert float(norm) == round(float(portion[:, 2].max()), 4)
        assert float(kl) == round(float(portion[:, 6].sum()) / n, 6)
        at, elapsed = end, float(wall)
    return store, visits, elapsed


def quote_test(raw, scores, sizes, bounds):
    assert raw.dtype == scores.dtype == torch.float32 and raw.ndim == 2
    assert torch.equal(F.log_softmax(raw, -1), scores)
    precise = F.log_softmax(raw.double(), -1)
    mask = valid_quote(precise, sizes, bounds, INTERVAL)
    old = (scores.unflatten(1, (-1, INTERVAL)).double().exp().sum((1, 2)) - 1).abs()
    new = (precise.exp().sum(1) - 1).abs()
    assert new.max().item() < 1e-11
    assert torch.equal(scores.isneginf(), precise.isneginf())
    assert torch.isfinite(scores[~precise.isneginf()]).all()
    assert torch.equal(scores.argmax(1), precise.argmax(1))
    # Test the old predicate unchanged, including its coverage and support tests.
    try:
        assert valid_quote(scores, sizes, bounds, INTERVAL) == mask
    except AssertionError as e:
        if not (old.max().item() >= 2e-5 and e.args == (old.max().item(),)):
            raise
    else:
        assert old.max().item() < 2e-5
    # Account for the difference by replaying the normalization alone.
    residual = (
        scores.double().exp().sum(1)
        - 1
        - (scores.double().exp() - precise.exp()).sum(1)
    ).abs()
    assert residual.max().item() < 1e-11
    return dict(
        raw=c.digest(raw.numpy().tobytes()),
        masks=mask,
        shape=list(scores.shape),
        native=old.tolist(),
        precise=new.tolist(),
        residual=residual.tolist(),
        rejected=int((old >= 2e-5).sum()),
    )


@torch.no_grad()
def replay(lessons, net, check):
    rows, counts, drift, errors = [], [], [], []
    original = F.log_softmax
    for lesson in lessons:
        for i in (0, int(lesson.pages[:, 1].argmax())):
            (field, bounds, q), _ = lesson.packet(lesson.batch([i]))
            args = (
                type(field)(*(x.cpu() for x in field)),
                bounds.cpu(),
                type(q)(*(x.cpu() for x in q)),
            )
            calls = []

            def trace(raw, *a, **kw):
                out = original(raw, *a, **kw)
                if out.ndim == 2:
                    calls.append((raw, out))
                return out

            with patch.object(F, "log_softmax", trace):
                r = net(*args)
            other = check(*args)
            (raw,) = [x for x, y in calls if y is r.positive.log_quote]

            def values(out):
                return (*out.positive, out.log_odds, out.script)

            row = []
            for idx, (x, y) in enumerate(zip(values(r), values(other), strict=True)):
                assert torch.equal(x, y)
                if idx == Reading._fields.index("log_quote"):
                    status = quote_test(raw, x, args[0].sizes, args[1])
                    errors.append(status)
                    counts.append(status["masks"])
                    drift.append(max(status["native"]))
                else:
                    assert torch.isfinite(x).all()
                row.append(c.digest(x.numpy().tobytes()))
            rows.append(row)
    assert sum(counts) > 0 and len(errors) == len(lessons) * 2
    return (rows, counts, drift), errors


def main(pin):
    arm = "carry"
    tick, b = s.begin(
        arm,
        *learn.dependencies(),
        s.path("preflight"),
        s.path("training-stop"),
        s.R / "restore.py",
        s.A / "numerics.md",
        "tests/test_carry_precision.py",
        gpu=True,
    )
    board = s.energy.energy()
    stop = c.read(s.path("training-stop"), STOP)
    pilot = s.read("preflight", pin)
    assert pilot["verified"] and stop["preflight"] == pin
    assert c.sha(s.R / "train.py") == stop["train"]
    assert c.sha("research/answer_address/restore.py") == stop["restore"]
    lines = (
        c.check(s.W.parent / (stop["unit"] + ".log"), stop["log"])
        .read_text()
        .splitlines()
    )
    assert lines[-1] == stop["last"]
    files = stop["files"]
    lessons, steps, info = learn.schedule(pilot["course"])
    assert info == pilot["plan"]
    store, visits, elapsed = ledger(lines, steps, info, lessons, files)
    net = learn.initial("cpu")
    shape = parameters(net)
    initial = signature(net)
    assert initial == pilot["initial"] == INITIAL and shape == pilot["parameters"]
    path = s.file(stop, "carry.safetensors")
    net.load_state_dict(load_file(str(path)), strict=True)
    assert all(torch.isfinite(v).all() for v in net.parameters())
    terminal = signature(net)
    assert terminal != initial
    check = learn.initial("cpu")
    check.load_state_dict(load_file(str(path)), strict=True)
    assert signature(check) == terminal
    restored, errors = replay(lessons, net.eval(), check.eval())
    first = [float(x.split()[-1]) for x in lines if x.startswith("quote ")]
    assert restored[2][: len(first)] == first
    assert not any(err["rejected"] for err in errors[: len(first) - 1])
    assert stop["last"] == "AssertionError: " + str(first[-1])
    assert first[-1] >= 2e-5
    report = []
    for k, n in enumerate(info["presented"]):
        part = store[[z.part == k for z in steps]]
        prob = part[:, 3:6].sum(0, dtype="f8") / n
        kl = float(part[:, 6].sum(dtype="f8") / n)
        assert abs(prob.sum() - 1) < 1e-5 and (kl > 0 if k < 4 else kl == 0)
        report.append(
            dict(
                updates=len(part),
                mean_loss=float(part[:, 0].sum(dtype="f8") / n),
                max_loss=float(part[:, 1].max()),
                action_mass=prob.tolist(),
                mean_kl=kl,
            )
        )
    s.finish(
        arm,
        tick,
        b,
        board=board,
        training_stop=STOP,
        precision=errors,
        scope="Training time rounded to the original 0.01 s log. Resources in training-stop.json. Board and cost here cover the order and restoration check alone.",
        preflight=pin,
        course=pilot["course"],
        parent=s.PIN,
        parameters=shape,
        coefficient=s.COEFFICIENT,
        initial=initial,
        terminal=terminal,
        plan=info,
        seconds=elapsed,
        files=files,
        visits=[int(x.sum()) for x in visits],
        training=report,
        restored=restored,
        trace=[
            "total_loss",
            "max_loss",
            "grad_norm",
            "quote",
            "number",
            "empty",
            "total_kl",
            "min_kl",
        ],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
