"""Check the exact training window, gradient, centering, save and reload."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import visual_values as v, network as n
from research.ink_prediction import bank, learner as l, study as old
from research.reading_field import study as d
from research.reading_rotation import precision
from research.visual_dialogue import blocks, common as c, learn, prepare
from . import study as s


def fresh(arm, device):
    torch.manual_seed(c.SEED)
    delta = v.Memory(arm).to(device)
    op = torch.optim.AdamW(
        delta.parameters(),
        lr=learn.rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    assert sum(p.numel() for p in delta.parameters()) == v.COUNT
    return delta, op


def cases(fd, turns, step, split, device):
    for j, indices in enumerate(split):
        block = bank.load(fd, turns, step, j, indices, device)
        sample = [turns[k]["student"] for k in indices]
        ids = [r["ids"] for r in sample]
        layout = v.Layout.from_rows(
            ids,
            block[0].size(1),
            device,
            expected=[sum(x["n"] for x in q["planes"]) for q in sample],
        )
        if layout.lengths != tuple(x["n"] for q in sample for x in q["planes"]):
            raise ValueError("Image boundary changed")
        yield block, layout


def first(spec, turns, device):
    seq, order = l.order(turns)
    assert spec["order"] == order
    with blocks.reader(
        bank.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as fd:
        return list(cases(fd, turns, 0, seq[0], device))


class Course:
    """Reuse the unmodified loss and optimiser, with one layout per microbatch."""

    def __init__(self, delta, iterator, observe=None):
        self.delta = delta
        self.items = iterator
        self.observe = observe
        self.trunk = None
        self.images = 0
        self.patches = 0

    @contextmanager
    def apply_to(self, trunk):
        assert self.trunk is None
        self.trunk = trunk
        try:
            yield
        finally:
            self.trunk = None

    def __iter__(self):
        if self.trunk is None:
            raise RuntimeError("Require an active suffix")
        for batch, layout in self.items:
            self.images += len(layout.lengths)
            self.patches += sum(layout.lengths)
            with self.delta.inject(self.trunk, layout, self.observe):
                yield batch

    def parameters(self):
        return self.delta.parameters()


def update(net, delta, op, cells, levels, step, observe=None):
    batch = Course(delta, cells, observe)
    row = l.step(net, batch, op, batch, levels, step)
    assert not delta.busy and batch.trunk is None and batch.patches >= batch.images > 0
    return row | dict(patches=batch.patches, images=batch.images)


def document(net):
    if any(p.requires_grad or p.grad is not None for p in net.parameters()):
        raise RuntimeError("Unexpected base gradient")
    return tuple(
        id(m)
        for m in net.model.language_model.layers[-v.BLOCKS :]
        if m.self_attn.v_proj._forward_hooks
    )


@torch.no_grad()
def states(net, cells, memory=None, observer=None):
    answers = []
    for (x, pos, _, q, y), layout in cells:
        if memory is None:
            hidden = n.complete(net.model, x, pos)
        else:
            with memory.inject(net.model, layout, observer):
                hidden = n.complete(net.model, x, pos)
        answers.append(l.select(hidden, q, y)[0])
    return torch.cat(answers)


def exercise(net, arm, cells, levels, base):
    device = base.device
    delta, op = fresh(arm, device)
    initial = learn.digest(delta.state_dict())
    assert torch.equal(states(net, cells, delta), base) and not document(net)
    analytic = [torch.zeros_like(t.B, dtype=torch.float64) for t in delta.transforms]
    counts = [0] * v.BLOCKS

    def observe(j, layout, x, original, change, written):
        assert torch.equal(written, original)
        source = x.detach()
        weights = delta.transforms[j].A.detach()

        def gradient(dy):
            counts[j] += 1
            with torch.no_grad():
                effect = dy.double()
                # Independently centre the incoming gradient, not the features.
                if arm == "detail":
                    effect = torch.cat(
                        [a - a.sum(0) / len(a) for a in effect.split(layout.lengths)]
                    )
                analytic[j].add_((effect.T @ source.double()) @ weights.T.double())

        written.register_hook(gradient)

    row = update(net, delta, op, cells, levels, 1, observe)
    assert all(m == sum(bool(layout.lengths) for _, layout in cells) for m in counts)
    factor = max(1.0, row["norm"] + 1.0e-6)
    errs = []
    for ref, t in zip(analytic, delta.transforms, strict=True):
        assert not bool(t.A.grad.any())
        reference = ref / factor
        err = float((t.B.grad.double() - reference).norm() / reference.norm())
        if not err < 1.0e-4:
            raise ArithmeticError(("Mismatch to derivative", err))
        errs.append(err)
    weight = learn.digest(delta.state_dict())
    expected = states(net, cells, delta)
    changed = int((base != expected).sum())
    assert weight != initial and changed > 0 and not document(net)
    with TemporaryDirectory(dir=s.W) as tmp:
        path = Path(tmp) / "initial.safetensors"
        raw = save({k: p.detach().cpu() for k, p in delta.state_dict().items()})
        path.write_bytes(raw)
        restored = v.read(arm, c.digest(raw), device, path)
        assert learn.digest(restored.state_dict()) == weight
        assert torch.equal(expected, states(net, cells, restored))
    one, alt = fresh(arm, device)
    assert update(net, one, alt, cells, levels, 1) == row
    assert learn.digest(one.state_dict()) == weight
    assert torch.equal(states(net, cells), base) and not document(net)
    return dict(
        first=row,
        initial=initial,
        updated=weight,
        changed=changed,
        positions=len(base),
        relative_errors=errs,
        observed=counts,
        discarded=True,
        restored=True,
    )


def main(prefix, ink):
    precision.fixed()
    t = s.begin("trial", True)
    spec = old.read("prefix", prefix)
    prior = old.read("fit-ink", ink)
    assert prior["prefix"] == prefix
    bindings = spec["bindings"] | s.bind(
        s.R / "trial.py",
        old.path("prefix"),
        old.path("fit-ink"),
        "research/reading_rotation/precision.py",
        c.M / "network.py",
    )
    gpu = {}
    checks = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        size = l.suffix_only(net)
        dev = net.lm_head.weight.device
        levels = l.hierarchy("ink", dev)
        assert l.describe(levels) == prior["groups"]
        group = first(spec, cache.turns, dev)
        base = states(net, group)
        for arm in v.ARMS:
            checks[arm] = exercise(net, arm, group, levels, base)
            print(
                arm,
                checks[arm]["changed"],
                max(checks[arm]["relative_errors"]),
                flush=True,
            )
        assert len(set(r["initial"] for r in checks.values())) == 1
    s.publish(
        "trial",
        t,
        bindings,
        checks=checks,
        prefix=prefix,
        ink=ink,
        resident=size,
        preflight=spec["preflight"],
        gpu=gpu,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
