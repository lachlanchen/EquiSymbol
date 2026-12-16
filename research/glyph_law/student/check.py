"""Exhaust every possible group on the first 16 training drawings, on one CPU."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path

import torch
from equisymbol.partition import PartitionTutor, _plan
from research.emit_stream_inline import receipt
from research.glyph_law.student import engine as f
from research.stream_legend import sha, write


def compare(student, teacher, h, t, targets):
    tutor = PartitionTutor(student, teacher)
    count = len(targets)
    plan = _plan(teacher.root(t).float() + teacher.bias, targets, tutor.singles, tutor.fan)
    groups = teacher.groups
    q = plan.others.softmax(-1)
    ids = torch.arange(count).repeat_interleave(groups)
    group = torch.arange(groups).repeat(count)
    repeated = type(plan)(*(field.index_select(0, ids) for field in plan))
    terms = tutor._score(h[ids], t[ids], repeated, group)
    soft = terms.transferred.reshape(count, groups)
    mean = (soft * q).sum(-1)
    uncertainty = ((soft - mean[:, None]).double().square() * q.double()).sum(-1)
    # Evaluate over every individual surface, independently of the
    # sampling probabilities and choice of anchor in _plan.
    with torch.no_grad():
        p = teacher.log_distribution(t).exp()
    cold = -student.log_distribution(h)
    exact = (cold * p).sum(-1)
    single = ((cold - exact[:, None]).double().square() * p.double()).sum(-1)
    hard = terms.supervised.reshape(count, groups)
    assert torch.equal(hard, hard[:, :1].expand_as(hard))
    hard0 = cold.gather(1, targets[:, None])[:, 0]
    torch.testing.assert_close(hard[:, 0], hard0, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(mean, exact, atol=2e-6, rtol=3e-6)
    assert (uncertainty <= single + 1e-9).all()
    assert torch.isfinite(soft).all() and torch.isfinite(cold).all()
    items = dict(hidden=h, **dict(student.named_parameters()))
    estimates = torch.autograd.grad(mean.sum(), tuple(items.values()))
    full = torch.autograd.grad(exact.sum(), tuple(items.values()))
    checks = {}
    for k, x, y in zip(items, estimates, full, strict=True):
        d = (x - y).double()
        rel = (d.norm() / y.double().norm().clamp_min(1e-12)).item()
        assert rel < 3e-5, (k, rel)
        checks[k] = dict(absolute=d.abs().max().item(), relative_norm=rel)
    return dict(
        positions=count,
        short_last=int(teacher.valid[-1].sum()),
        surfaces=teacher.total,
        groups=groups,
        labels_in_groups=int((targets >= tutor.singles).sum()),
        mean_cross_entropy=exact.mean().item(),
        maximum_abs_nats=(mean - exact).abs().max().item(),
        hard_abs_nats=(hard[:, 0] - hard0).abs().max().item(),
        gradients=checks,
        mean_variance_one_teacher_symbol=single.mean().item(),
        mean_variance_estimate=uncertainty.mean().item(),
        smaller_variance=int((uncertainty < single).sum()),
        mean_residual_mass=plan.remainder.mean().item(),
    )


def run():
    if f.AUDIT.exists():
        raise FileExistsError("Preserve the first verified result")
    start = perf_counter()
    f.src.bounds(8, False)
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    cert = f.source()
    plan, schedule = f.order()
    data = f.old.Batches.open(plan, "cpu")
    b, index, truth, _ = f.sample(data, 0, 0)
    assert len(truth) >= 16 and len(b.event) >= 16 and index[15] < 16 * b.event.size(1)
    # Match the original view and noise draw, then retain the first 16 rows only.
    idx = index < 16 * b.event.size(1)
    ix = index[idx]
    target = truth[idx]
    b = b._replace(
        history=type(b.history)(*(field[:16] for field in b.history)),
        **{k: v[:16] for k, v in b._asdict().items() if k != "history"},
    )
    del data
    model, teacher = f.initialized(cert, "cpu", True)
    identity = f.src.state(model)
    with torch.no_grad():
        h = f.logits(model, b, ix).hidden
        t = f.logits(teacher, b, ix, clean=True).hidden
        base = f.old.categorical(model, b, ix, target)
    checked = compare(model.paint, teacher.paint, h[:16].requires_grad_(), t[:16], target[:16])
    loss, parts = f.guided_loss(
        model,
        teacher,
        PartitionTutor(model.paint, teacher.paint),
        b,
        ix,
        target,
        torch.Generator().manual_seed(f.SEED + 10000000),
    )
    torch.testing.assert_close(base, parts[0], rtol=1e-6, atol=1e-5)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert f.src.state(model) == identity and f.src.state(teacher) == cert["selected"]
    valid = int((b.event != f.learn.pen.IGNORE).sum())
    structure = dict(
        rows=16,
        draws=len(ix),
        valid=valid,
        arm_losses=parts.tolist(),
        supervised=float(base),
        objective=loss.item(),
        tensors=len(list(model.parameters())),
    )
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    result = dict(
        protocol=f.PROTOCOL,
        engine=f.pins(),
        source=cert,
        initial=identity,
        schedule=schedule,
        code=sha(__file__),
        torch=str(torch.__version__),
        batch=0,
        lane=0,
        comparison=checked,
        training_path=structure,
        cost=cost,
    )
    write(f.AUDIT, result)
    print(
        "terminal",
        sha(f.AUDIT),
        checked["maximum_abs_nats"],
        checked["smaller_variance"],
        cost,
        flush=True,
    )


if __name__ == "__main__":
    run()
