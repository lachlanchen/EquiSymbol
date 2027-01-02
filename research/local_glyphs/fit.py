"""Train two temporary alphabets against the same frozen bilingual writer."""

import sys
import time
import torch
from safetensors.torch import load_file, save
from equisymbol.local_glyphs.simplex import Active, Tables
from equisymbol.following_ink.runs import ALPHABET
from research.following_ink import initialize, batches
from . import study as s, course as q
from .study import c, fi

KINDS = ("free", "frame")
RATES = (0.001, 0.02)


def inherit(pin, device="cuda"):
    fit = fi.read("fit", pin)
    assert fit["bank"] == q.BANK
    path = fi.file(fit, "writer.safetensors")
    result = initialize.restore(q.spec(), path, device).requires_grad_(False)
    assert initialize.describe(result) == fit["params"]
    return result, fit


def signature(tables):
    return c.digest(
        b"".join(
            bytes(memoryview(u.detach().contiguous().cpu().numpy())) for u in tables()
        )
    )


def setup(base):
    options = {name: Tables.from_writer(base, name) for name in KINDS}
    # Use the device value of exp(log scale) in both arms, even when the CPU
    # and CUDA elementary functions round their last bit differently.
    with torch.no_grad():
        initial = options["frame"]()
        options["free"].rows.copy_(torch.stack(initial[:2]))
        options["free"].bias.copy_(initial[2])
    for a, b in zip(options["free"](), options["frame"](), strict=True):
        if not torch.equal(a, b):
            raise ValueError("Initial actions have different embeddings")
    assert signature(options["frame"]) == signature(options["free"])
    return options


def asset(k):
    return k + ".safetensors"


def restore(base, k, path):
    obj = Tables.from_writer(base, k)
    obj.load_state_dict(load_file(str(path)), strict=True)
    return obj.eval().requires_grad_(False)


def optimizer(tables):
    vectors, scalars = [], []
    for key, x in tables.named_parameters():
        (scalars if key in ("scale", "bias") else vectors).append(x)
    groups = [
        dict(params=g, lr=a, peak=a)
        for g, a in zip((vectors, scalars), RATES, strict=True)
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0, foreach=False)


def step(base, tables, opt, inputs, scale):
    x, letters, pos, y, count = inputs
    if opt:
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = group["peak"] * scale
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        action = Active(base, tables, count[:, 0]).teach(x, letters, pos)
        loss, _ = action.nll(y)
    norm = loss.new_zeros(())
    if opt:
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            tables.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
    with torch.no_grad():
        pred = action.masses()[1].argmax(-1) + 1
        use = y.ne(0)
        obj = y.ge(ALPHABET)
        correct = pred.eq(y)
        return torch.stack(
            (loss, norm, use.sum(), correct.sum(), obj.sum(), (correct & obj).sum())
        )


def report(z):
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite optimizer record")
    n = z[:, 2].sum()
    return dict(
        nll=float(z[:, 0].dot(z[:, 2]) / n),
        targets=int(n),
        correct=int(z[:, 3].sum()),
        local=int(z[:, 4].sum()),
        local_correct=int(z[:, 5].sum()),
        max_norm=float(z[:, 1].max()),
    )


def run(base, tables, data, plan, fit):
    torch.cuda.synchronize()
    start = time.monotonic()
    opt = optimizer(tables) if fit else None
    records = []
    with torch.set_grad_enabled(fit):
        for i, block in enumerate(plan):
            metric = step(
                base,
                tables,
                opt,
                q.batch(data, block),
                batches.times(i, len(plan)) if fit else 0,
            )
            records.append(metric.detach())
            if fit and (i + 1) % 64 == 0:
                print(
                    tables.kind,
                    i + 1,
                    round(float(metric[0]), 5),
                    round(time.monotonic() - start, 3),
                    flush=True,
                )
    history = torch.stack(records).cpu().double()
    return history, dict(**report(history), seconds=time.monotonic() - start)


def bindings(pin):
    return [
        *q.files(),
        s.R / "fit.py",
        fi.R / "initialize.py",
        fi.R / "batches.py",
        fi.R / "fit.py",
        c.check(fi.path("fit"), pin),
        s.path("course"),
    ]


def main(plan, parent):
    t, b = s.begin("fit", *bindings(parent), gpu=True, limit=14)
    manifest = s.read("course", plan)
    assert manifest["extension"] == q.EXTENSION and manifest["bank"] == q.BANK
    source = q.intake()
    ink, en = q.pipeline()
    training = q.split(ink, en, source, True)
    checking = q.split(ink, en, source, False)
    order = list(s.rows(manifest, q.ORDER))
    assert list(q.sequence(training, True)) == order
    calibration = list(q.sequence(checking, False))
    board = fi.earlier.energy.energy()
    base, inherited = inherit(parent)
    assert not any(x.requires_grad for x in base.parameters())
    results = {}
    files = {}
    for key, tables in setup(base).items():
        first = signature(tables)
        records, train = run(base, tables, training, order, True)
        assert train["targets"] == manifest["decisions"] * q.EPOCHS
        assert train["local"] == manifest["temporary"] * q.EPOCHS
        _, val = run(base, tables, checking, calibration, False)
        assert all(torch.isfinite(v).all() for v in tables.parameters())
        final = signature(tables)
        assert final != first and all(p.grad is None for p in base.parameters())
        hist = key + ".jsonl.gz"
        files[hist] = c.rows(s.W / hist, records.tolist())
        files[asset(key)] = c.install(
            s.W / asset(key), lambda f: f.write(save(tables.state_dict()))
        )
        assert signature(restore(base, key, s.W / asset(key))) == final
        results[key] = dict(
            initial=first,
            terminal=final,
            updates=len(records),
            training=train,
            calibration=val,
            parameters=sum(z.numel() for z in tables.parameters()),
            buffer=sum(z.nbytes for z in tables.buffers()),
            bytes=(s.W / asset(key)).stat().st_size,
        )
        print(key, results[key], flush=True)
    s.finish(
        "fit",
        t,
        b,
        board=board,
        course=plan,
        parent=parent,
        results=results,
        base=inherited["params"],
        weights=inherited["files"]["writer.safetensors"],
        files=files,
        rates=RATES,
        torch=torch.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
