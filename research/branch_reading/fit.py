"""Update the same 11 blocks from identical pictures in both attention conditions."""

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save
import torch
import torch.nn.functional as F
from equisymbol.ink_span.answer import Model
from equisymbol.branches import network, optics
from research.ink_span import weights
from research.ink_span.fit import state_id, rate, LR
from research.whole_intervals import events
from . import study as b
from .study import c, s, old

SIZE = 8
PASSES = 3
LIMIT = 9216


def batches(roster, seed=b.SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    length = np.array(
        [sum(r["widths"]) + 3 + 2 * (len(r["widths"]) - 2) for r in roster]
    )
    for epoch in range(PASSES):
        permutation = rng.permutation(len(roster))
        for i in range(0, len(roster), 512):
            part = permutation[i : i + 512]
            part = part[np.argsort(length[part], kind="stable")]
            for j in range(0, len(part), SIZE):
                yield epoch, part[j : j + SIZE]


def split(batch):
    """Same microbatches and denominator for both fits even on the longest forms."""
    widths = [r["widths"] for r in batch]
    upper = sum(len(x) - 2 for x in widths) * max(
        5 + sum(x[:2]) + max(x[2:]) for x in widths
    )
    if upper > LIMIT:
        mid = len(batch) // 2
        assert mid > 0
        yield from split(batch[:mid])
        yield from split(batch[mid:])
    else:
        yield batch


def observations(receipt):
    roster = list(c.consume(b.W / "manifest.gz", receipt["files"]["manifest.gz"]))
    path = c.check(b.W / "eye.f32", receipt["files"]["eye.f32"])
    assert len(roster) == receipt["images"]
    n = 0
    for row in roster:
        assert row["offset"] == n and 0 <= row["choice"] < len(row["widths"]) - 2
        n += sum(row["widths"])
    assert n == receipt["positions"] and path.stat().st_size == n * 96 * 4
    data = torch.empty((n, 96), device="cuda", dtype=torch.float32)
    with open(path, "rb") as f:
        for v in data.split(131072):
            v.copy_(
                torch.from_numpy(
                    np.fromfile(f, dtype="<f4", count=v.numel()).reshape(-1, 96)
                )
            )
        assert f.read(1) == b""
    return roster, data


def prepare(rows, mode, camera, student, data):
    schedule = network.plan([r["widths"] for r in rows], mode)
    ind = np.concatenate(
        [
            np.arange(r["offset"], r["offset"] + sum(r["widths"]), dtype=np.int64)
            for r in rows
        ]
    )
    y = torch.tensor([r["choice"] for r in rows], device=data.device, dtype=torch.long)
    with torch.no_grad():
        x = optics.project(camera, student, data[torch.from_numpy(ind).to(data.device)])
    return x, schedule, y


def main(mode, pin):
    assert mode in b.CONDITIONS
    t, bound = b.begin(
        mode,
        b.path("course"),
        b.R / "fit.py",
        b.R / "course.py",
        old.R / "events.py",
        s.R / "fit.py",
        s.file("scan"),
        *b.model_files(),
        gpu=True,
    )
    receipt = b.read("course", pin)
    ancestor = b.prior()
    assert receipt["whole"] == b.WHOLE and receipt["scan"] == old.OPTICS and LR == 2e-5
    scan = b.optical()
    out = b.W / (mode + ".safetensors")
    assert not out.exists()
    torch.manual_seed(b.SEED)
    meter = s.energy()
    roster, data = observations(receipt)
    base = Model.restore(
        s.EYE, scan["state"], old.W / "whole.safetensors", ancestor["state"]
    )
    student = base.language
    initial = state_id(student)
    assert initial == ancestor["final"]
    student = student.cuda()
    camera = base.optical.cuda().eval()
    student.reader.requires_grad_(True).train()
    params = list(student.reader.parameters())
    assert len(student.reader.body) == 11
    handles = events.regularize(student.reader)
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    n = PASSES * ((len(roster) + SIZE - 1) // SIZE)
    order = sha256()
    units = sha256()
    sizes = [0] * PASSES
    stamp = perf_counter()
    views = micro = work = cells = 0
    records = []
    logs = []
    for k, (epoch, ids) in enumerate(batches(roster)):
        optim.param_groups[0]["lr"] = rate(k, n)
        optim.zero_grad(set_to_none=True)
        sizes[epoch] += len(ids)
        order.update(np.asarray(ids, dtype="<i8").tobytes())
        loss_total = hit_total = 0
        for group in split([roster[i] for i in ids]):
            units.update(bytes([len(group)]))
            inputs, layout, gold = prepare(group, mode, camera, student, data)
            micro += 1
            cells += layout.cells
            work += layout.work
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = network.score(student, inputs, layout)
            loss = F.cross_entropy(scores, gold, reduction="sum")
            (loss / len(ids)).backward()
            loss_total = loss_total + loss.detach()
            hit_total = hit_total + (scores.detach().argmax(-1) == gold).sum()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        views += len(ids)
        records.append(torch.stack((loss_total, hit_total.float(), norm.detach())))
        if k == 0 or (k + 1) % 100 == 0 or k + 1 == n:
            a = torch.stack(records).float().cpu()
            if not torch.isfinite(a).all():
                raise ArithmeticError("Nonfinite cross entropy or gradient")
            rec = dict(
                epoch=epoch + 1,
                step=k + 1,
                updates=len(a),
                elapsed=perf_counter() - stamp,
                views=views,
                ce=float(a[:, 0].double().sum() / views),
                correct=int(a[:, 1].sum()),
                max_norm=float(a[:, 2].max()),
                peak=int(torch.cuda.max_memory_allocated()),
            )
            print(
                mode,
                k + 1,
                "of",
                n,
                "loss",
                round(rec["ce"], 4),
                "hits",
                rec["correct"],
                "/",
                views,
                "s",
                round(rec["elapsed"], 1),
                "MiB",
                rec["peak"] >> 20,
                flush=True,
            )
            logs.append(rec)
            views = 0
            records = []
    for h in handles:
        h.remove()
    assert k + 1 == n and sizes == [len(roster)] * PASSES
    assert cells == PASSES * receipt["positions"] and views == 0
    student.eval()
    with torch.inference_mode():
        expected = network.score(student, inputs, layout).cpu()
    student = student.cpu()
    finish = state_id(student)
    assert finish != initial
    file_id = c.install(
        out,
        lambda f: f.write(
            save({k: v.contiguous() for k, v in student.state_dict().items()})
        ),
    )
    replica = Model.restore(s.EYE, scan["state"], out, file_id)
    assert state_id(replica.language) == finish
    with torch.inference_mode():
        actual = network.score(replica.language.cuda(), inputs, layout).cpu()
    assert torch.equal(actual, expected) and torch.isfinite(actual.max(-1).values).all()
    count = weights.footprint(student)["saved"] + weights.footprint(camera)["saved"]
    assert count == ancestor["total"]
    b.emit(
        mode,
        t,
        bound,
        course=pin,
        whole=b.WHOLE,
        initial=initial,
        final=finish,
        state=file_id,
        seed=b.SEED,
        sizes=sizes,
        steps=n,
        batch=SIZE,
        learning_rate=LR,
        dropout=0.1,
        order=order.hexdigest(),
        grouping=units.hexdigest(),
        microbatches=micro,
        observed=cells,
        padded_work=work,
        trainable=sum(v.numel() for v in params),
        total=count,
        file_bytes=out.stat().st_size,
        context=weights.footprint(student),
        optical=weights.footprint(camera),
        replayed=True,
        logs=logs,
        board=s.measure(meter),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
