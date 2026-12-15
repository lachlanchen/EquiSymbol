"""Inspect step-zero equality on the first training page in each registered condition."""

from __future__ import annotations

from time import perf_counter
import sys
import torch
from research import train_stream_landmarks as t
from radial.stream_landmarks import features


def diff(a, b):
    finite = torch.isfinite(a) & torch.isfinite(b)
    return dict(
        errors=int((a != b).sum()),
        magnitude=float((a[finite] - b[finite]).abs().max()) if finite.any() else None,
        mask=int((torch.isfinite(a) != torch.isfinite(b)).sum()),
        nan=int(b.isnan().sum()),
    )


@torch.no_grad()
def trace(model, page, bank):
    activity = {}
    hooks = []
    for n, m in model.named_modules():

        def capture(layer, args, y, key=n):
            if isinstance(y, torch.Tensor):
                activity[key] = y.detach().clone()

        hooks.append(m.register_forward_hook(capture))
    z = model(page, bank)
    for h in hooks:
        h.remove()
    return activity, z


@torch.no_grad()
def run(parentpin):
    start = perf_counter()
    with t.job(0.64) as owner:
        meta = t.read(t.REG)
        with torch.enable_grad():
            assert t.manifest(meta["compiled"]) == meta
        parent = t.Reader.load("shift", parentpin, device=owner.device).layer
        models = {a: t.initialize(parent, a) for a in t.ARMS}
        for model in models.values():
            t.setup(model, owner.device)
            model.eval()
            assert all(torch.equal(v, model.state_dict()[k]) for k, v in parent.state_dict().items())
            assert not any(p.count_nonzero() for p in model.extension.parameters())
        order, en, cn = t.prepare(t.read(t.plan.REPORT), owner.device)
        done = set()
        for key, size, _, ids in order:
            paired = key != "en"
            if paired in done:
                continue
            done.add(paired)
            table = cn if paired else en
            page, _ = table.get(size, t.prev.interleave(ids[:1]) if paired else ids[:1])
            ref, old = trace(parent, page, table.bank)
            for name, model in models.items():
                d, new = trace(model, page, table.bank)
                train_parent = parent.requires_grad_(True)(page, table.bank)
                parent.requires_grad_(False)
                still = model.requires_grad_(False)(page, table.bank)
                model.requires_grad_(True)
                print(
                    "matched gradient flags",
                    key,
                    name,
                    "trainable",
                    diff(new, train_parent),
                    "frozen",
                    diff(old, still),
                )
                lin = model.field.detail
                w = lin.weight
                b, width = page.source.shape
                # Page-aligned overlapping three-cell windows share storage.
                z = (
                    torch.arange(b * width * 32, device=w.device, dtype=torch.float32)
                    .reshape(b, width, 32)
                    .remainder(57)
                    / 57
                )
                x = (
                    torch.nn.functional.pad(z, (0, 0, 1, 1))
                    .unfold(1, 3, 1)
                    .transpose(2, 3)
                    .reshape(b, width, 96)
                )
                print(
                    "stride probe",
                    x.stride(),
                    "float32",
                    diff(torch.nn.functional.linear(x, w), torch.nn.functional.linear(x, w.detach())),
                    "contiguous",
                    diff(
                        torch.nn.functional.linear(x.contiguous(), w),
                        torch.nn.functional.linear(x.contiguous(), w.detach()),
                    ),
                )
                f = features(page.source, page.sizes, name)
                print(
                    key,
                    name,
                    "parent",
                    diff(old, new),
                    "feature",
                    diff(features(page.source.cpu(), page.sizes.cpu(), name), f.cpu()),
                    "zero_maps",
                    [p(f).abs().amax().item() for p in (model.extension.entry, model.extension.exit)],
                )
                other = t.Selector.states(model, page, table.bank)
                print(
                    "original path",
                    diff(parent.states(page, table.bank), other),
                    "same module",
                    diff(other, model.states(page, table.bank)),
                )
                print(
                    "first changes",
                    [(k, diff(v, d[k])) for k, v in ref.items() if k in d and not torch.equal(v, d[k])][
                        :4
                    ],
                )
                print(
                    "buffers",
                    [
                        (k, diff(b, dict(model.named_buffers())[k]))
                        for k, b in parent.named_buffers()
                        if not torch.equal(b, dict(model.named_buffers())[k])
                    ][:4],
                )
            if len(done) == 2:
                break
        print("usage", t.guard(start))


if __name__ == "__main__":
    run(sys.argv[1])
