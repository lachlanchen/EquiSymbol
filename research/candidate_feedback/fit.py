"""Three one-pass readers. Predict also matches an intact teacher on the other face."""

from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save
import torch
import torch.nn.functional as F

from equisymbol.ink_span.answer import Model
from equisymbol.candidate_feedback import network
from research.ink_span import weights
from research.ink_span.fit import state_id, rate, LR
from research.whole_intervals import events
from research.branch_reading.fit import (
    batches,
    split,
    prepare,
    observations,
    SIZE,
    PASSES,
)
from . import study as a
from .study import b, c, s, old


def partners(roster):
    table = {}
    for x, y in zip(roster[::2], roster[1::2], strict=True):
        assert x["face"] == 0 and y["face"] == 1
        for k in ("id", "doc", "choice", "genre"):
            assert x[k] == y[k]
        assert len(x["widths"]) == len(y["widths"]) and x["source"] != y["source"]
        table[x["offset"]] = y
        table[y["offset"]] = x
    assert len(table) == len(roster)
    return table


def main(mode, pin):
    assert mode in a.FITS
    kind = "open" if mode == "open" else "relay"
    t, bound = a.begin(
        mode, a.path("roster"), a.R / "fit.py", *a.model_files(), gpu=True
    )
    registered = a.read("roster", pin)
    receipt, teacher_fit, baseline = a.previous()
    assert registered["enough"] and registered["training"] == a.COURSE
    ancestor = b.prior()
    assert receipt["whole"] == b.WHOLE and receipt["scan"] == old.OPTICS and LR == 2e-5
    scan = b.optical()
    out = a.W / (mode + ".safetensors")
    assert not out.exists()
    torch.manual_seed(b.SEED)
    meter = s.energy()
    roster, data = observations(receipt)
    paired = partners(roster)
    rng = np.random.Generator(np.random.PCG64(a.SEED))
    teacher = None
    if mode == "predict":
        teacher = Model.restore(
            s.EYE, scan["state"], b.W / "full.safetensors", teacher_fit["state"], "cuda"
        ).language
        assert not teacher.training and all(
            not p.requires_grad for p in teacher.parameters()
        )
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
    assert n == teacher_fit["steps"] == 7395
    views = micro = work = cells = 0
    second_work = teacher_work = teacher_cells = hidden = 0
    masks = sha256()
    records = []
    logs = []
    for k, (epoch, ids) in enumerate(batches(roster)):
        optim.param_groups[0]["lr"] = rate(k, n)
        optim.zero_grad(set_to_none=True)
        sizes[epoch] += len(ids)
        order.update(np.asarray(ids, dtype="<i8").tobytes())
        loss_total = hit_total = 0
        error = data.new_zeros(2)
        for group in split([roster[i] for i in ids]):
            units.update(bytes([len(group)]))
            inputs, layout, gold = prepare(group, "shared", camera, student, data)
            micro += 1
            cells += layout.cells
            work += layout.work
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = network.read(student, inputs, layout, kind).scores
            loss = F.cross_entropy(scores, gold, reduction="sum")
            (loss / len(ids)).backward()
            if teacher is not None:
                targets = [paired[r["offset"]] for r in group]
                with torch.no_grad():
                    other, tl, _ = prepare(targets, "full", camera, teacher, data)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        target = network.read(teacher, other, tl, "full")
                erased = network.erase(layout, rng)
                masks.update(np.packbits(erased).tobytes())
                hidden += int(erased.sum())
                teacher_work += tl.work
                teacher_cells += tl.cells
                second_work += layout.work
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted = network.read(
                        student, inputs, layout, kind, erased=erased
                    )
                states, logits = network.predictive_loss(predicted, target)
                terms = torch.stack((states.sum(), logits.sum()))
                error += terms.detach()
                ((0.5 * terms[0] + 0.02 * terms[1]) / len(ids)).backward()
            loss_total = loss_total + loss.detach()
            hit_total = hit_total + (scores.detach().argmax(-1) == gold).sum()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        views += len(ids)
        records.append(
            torch.stack((loss_total, hit_total.float(), norm.detach(), *error))
        )
        if k == 0 or (k + 1) % 100 == 0 or k + 1 == n:
            a_log = torch.stack(records).float().cpu()
            if not torch.isfinite(a_log).all():
                raise ArithmeticError("Nonfinite cross entropy or gradient")
            rec = dict(
                epoch=epoch + 1,
                step=k + 1,
                updates=len(a_log),
                elapsed=perf_counter() - stamp,
                views=views,
                ce=float(a_log[:, 0].double().sum() / views),
                correct=int(a_log[:, 1].sum()),
                max_norm=float(a_log[:, 2].max()),
                state_mse=float(a_log[:, 3].double().sum() / views),
                logit_mse=float(a_log[:, 4].double().sum() / views),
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
    assert (order.hexdigest(), units.hexdigest(), work) == (
        baseline["order"],
        baseline["grouping"],
        baseline["padded_work"],
    )
    if teacher is not None:
        assert teacher_cells == cells and second_work == work and hidden > 0
        assert state_id(teacher.cpu()) == teacher_fit["final"]
    student.eval()
    with torch.inference_mode():
        expected = network.read(student, inputs, layout, kind).scores.cpu()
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
        actual = network.read(
            replica.language.cuda(), inputs, layout, kind
        ).scores.cpu()
    assert torch.equal(actual, expected) and torch.isfinite(actual.max(-1).values).all()
    count = weights.footprint(student)["saved"] + weights.footprint(camera)["saved"]
    assert count == ancestor["total"]
    a.emit(
        mode,
        t,
        bound,
        roster=pin,
        course=a.COURSE,
        feedback=kind,
        teacher=a.FULL if teacher is not None else None,
        mask_seed=a.SEED if teacher is not None else None,
        erased_positions=hidden,
        masks=masks.hexdigest() if hidden else None,
        masked_work=second_work,
        teacher_work=teacher_work,
        teacher_observed=teacher_cells,
        state_weight=0.5 if hidden else 0,
        logit_weight=0.02 if hidden else 0,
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
