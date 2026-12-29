"""Verify physical layouts and a complete reset of each optimization step."""

import sys
import numpy as np
import torch
from equisymbol.glyph_measure import transport
from research.ink_span import optics
from research.reading_refocus import focus as f
from . import course, loss, study as s
from .study import c

SUPPORT = [s.R / f"{k}.py" for k in ("preflight", "loss", "course")]
SUPPORT.extend(
    [*s.COMMON, s.PROGRAM, s.path("charts"), s.path("reservation"), s.A / "method.md"]
)


def verify(batch):
    inds, weights = loss.truth(batch, "flow")
    matrix = torch.zeros_like(batch["occupied"]).scatter_(
        1, inds.flatten(1), weights.flatten(1)
    )
    assert matrix.shape == (s.BATCH, optics.WIDTH // 4)
    assert batch["last"].max() <= optics.WIDTH
    assert (inds.flatten(1).diff(dim=1) > 0).all()
    assert batch["erased"].any() and (batch["width"] >= 8).all()
    centre = 4 * batch["site"] + batch["shift"]
    left = centre - batch["width"] // 2
    check = (left + (batch["width"] - 1).double() * 0.5).cpu().numpy()
    x = np.arange(matrix.shape[1]) * 4 + 1.5
    rows = matrix.cpu().numpy()
    for row, y in zip(rows, check, strict=True):
        t = transport(row)
        assert t.count == s.SIZE
        np.testing.assert_array_equal(t.mean(x), y)
        np.testing.assert_array_equal(
            np.bincount(t.site, weights=t.weight, minlength=len(row)), row
        )
    return matrix, dict(
        checks=check.size,
        sites=matrix.numel(),
        natural=int(batch["formation"].sum()),
        interrupted=int((batch["erased"] > 0).sum()),
        widths=[int(batch["width"].min()), int(batch["width"].max())],
    )


def analytic(reader, batch, actual):
    reader.eval()
    with torch.no_grad():
        pred, _ = reader(batch["gray"])
    eta = pred[..., 0].detach().double().requires_grad_(True)
    p = eta.sigmoid()
    a, b = loss.risk(p, actual)
    grad = torch.autograd.grad(0.5 * a + 2 * b, eta)[0]
    manual = loss.gradient(p.detach() - actual) * p.detach() * (1.0 - p.detach())
    error = (grad - manual).abs().max().item()
    assert error < 1e-12
    with torch.no_grad():
        direct, _ = optics.cost(
            reader, dict(batch, valid=batch["formation"].new_ones((s.BATCH,)))
        )
        current, _ = loss.objective(reader, batch, "point", False)
    torch.testing.assert_close(current, direct, atol=5e-6, rtol=2e-6)
    return dict(
        gradient=error, point=float(current), point_error=float(abs(current - direct))
    )


def main(pin):
    tick, b = s.begin("preflight", *SUPPORT, gpu=True)
    data = s.read("charts", pin)
    assert (
        data["course"] == s.COURSE
        and s.read("reservation", data["reservation"])["eligible"]
    )
    f.setup(s.SEEDS[0])
    energy = s.old.old.energy()
    teacher, learner, directions, stamp = f.load("cuda")
    assert teacher.basis.shape == learner.basis.shape
    original = f.fingerprint(teacher)
    assert f.fingerprint(learner) == original
    library = course.Library(data, s.SEEDS[0])
    torch.manual_seed(s.SEEDS[0])
    batch = library.batch(0)
    matrix, sample = verify(batch)
    tests = analytic(learner, batch, matrix)
    params = [p for p in learner.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0006, fused=True)
    updates = {}
    for arm in s.ARMS:
        opt.state.clear()
        opt.zero_grad(set_to_none=True)
        learner.load_state_dict(teacher.state_dict())
        learner.train()
        val, row = loss.objective(learner, batch, arm)
        val.backward()
        idx = loss.truth(batch, arm)[0].flatten(1)
        tests_in_order = idx[:, 1:] > idx[:, :-1]
        assert tests_in_order.all()
        legacy = float(tests_in_order.float().mean())
        print(arm, tests_in_order.numel(), legacy, row.tolist(), flush=True)
        assert row[-1] == 0 and row[-2] == 1 and torch.isfinite(row).all(), row.tolist()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert all(p.grad is None for p in teacher.parameters())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        assert f.fingerprint(learner) != original and torch.equal(
            learner.basis, teacher.basis
        )
        updates[arm] = dict(
            values=dict(zip(loss.STATS, row.tolist(), strict=True)),
            norm=norm.item(),
            legacy_mean=legacy,
            checks=tests_in_order.numel(),
        )
    opt.state.clear()
    opt.zero_grad(set_to_none=True)
    learner.load_state_dict(teacher.state_dict())
    assert f.fingerprint(learner) == f.fingerprint(teacher) == original
    s.finish(
        "preflight",
        tick,
        b,
        charts=pin,
        reservation=data["reservation"],
        initial=original,
        model=stamp,
        params=f.counts(learner),
        steps=s.STEPS,
        batch=s.BATCH,
        reset=True,
        probe=updates,
        tests=tests,
        first_sample=sample,
        order=library.permutation,
        pixels=c.digest(batch["gray"].cpu().numpy().tobytes()),
        directions=c.digest(directions.cpu().numpy().tobytes()),
        board=s.old.board(energy),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
