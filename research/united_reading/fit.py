"""Sequential specialists versus one schedule with or without address prediction."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save
from equisymbol.ink_span.answer import Model
from equisymbol.branches import network
from research.ink_span import weights
from research.ink_span.fit import state_id, batches, pack, rate, LR, SIZE, EPOCHS
from research.whole_intervals import ancestor, events
from research.whole_intervals.fit import load_course
from research.branch_reading import fit as options
from . import study as u
from . import transfer as tr
from .study import s, b, w, c


def motion(teacher, student, x, g, index, labels, rng):
    args = g["segment"], g["live"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, z = student.reader(x, *args)
    primary, info = events.loss(z, g, labels[0][index], labels[1][index], True)
    primary.backward()
    size = len(index)
    aux, missing = primary.detach().new_zeros(2)
    if teacher is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            intact = teacher.reader(x, *args)[1]
        target = tr.marginals(intact, g["valid"])
        masked, missing = tr.hide_span(x, g["valid"], rng)
        student.reader.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = student.reader(masked, *args)[1]
        aux = 0.5 * tr.crops(prediction, target, g["valid"]).mean()
        aux.backward()
        student.reader.train()
    return torch.stack(
        (primary.detach() * size, aux.detach() * size, info[3], missing.float())
    )


def panels(teacher, student, x, layout, gold, widths, batch_size, rng):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = network.score(student, x, layout)
    primary = F.cross_entropy(z, gold, reduction="sum")
    (primary / batch_size).backward()
    aux, missing = primary.detach().new_zeros(2)
    if teacher is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            intact = network.score(teacher, x, layout)
        masked, missing = tr.hide_options(x, widths, rng)
        student.reader.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = network.score(student, masked, layout)
        aux = tr.panels(prediction, intact).sum()
        (aux / batch_size).backward()
        student.reader.train()
    hits = (z.detach().argmax(1) == gold).sum()
    return torch.stack((primary.detach(), aux.detach(), hits.float(), missing.float()))


def checksum(state):
    return c.digest(state.cpu().numpy().tobytes())


def logs_at(logs, records, steps, stamp, views):
    data = torch.stack([row for _, row in records]).float().cpu()
    if not torch.isfinite(data).all():
        raise ArithmeticError("Nonfinite loss or gradient")
    item = dict(
        step=steps,
        elapsed=perf_counter() - stamp,
        max_norm=data[:, 4].max().item(),
        peak=torch.cuda.max_memory_allocated(),
    )
    for mode, n in sorted(views.items()):
        stats = data[[i for i, (k, _) in enumerate(records) if k == mode], :4]
        parts = stats.double().sum(0).tolist()
        item[mode] = dict(
            photos=n,
            updates=len(stats),
            primary=parts[0] / n,
            extra=parts[1] / n,
            endpoint_hits=int(parts[2]),
            masked=int(parts[3]),
        )
    logs.append(item)
    return item


def main(arm, screen_pin):
    assert arm in u.FITS
    t, bound = u.begin(
        arm,
        u.R / "fit.py",
        u.R / "transfer.py",
        u.path("screen"),
        u.A / "proof.json",
        b.path("full"),
        b.path("course"),
        b.R / "fit.py",
        b.R / "course.py",
        w.path("course"),
        w.path("ancestor"),
        w.R / "fit.py",
        w.R / "course.py",
        w.R / "events.py",
        w.R / "ancestor.py",
        s.R / "fit.py",
        s.R / "alphabet.py",
        *b.model_files(),
        s.file("scan"),
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    bound.update(w.assets())
    scr = u.read("screen", screen_pin)
    assert scr["courses"] == [u.SPAN, u.OPTION]
    a, f = u.teachers()
    assert w.read("ancestor", u.INIT)["card"] == w.PERT
    scan = b.optical()
    meta = s.load("alphabet", scan["alphabet"])
    sdata = w.read("course", u.SPAN)
    odata = b.read("course", u.OPTION)
    assert sdata["scan"] == odata["scan"] == w.OPTICS
    assert (SIZE, options.SIZE, EPOCHS, options.PASSES, LR) == (16, 8, 3, 3, 0.00002)
    out = u.W / (arm + ".safetensors")
    assert not out.exists()
    torch.manual_seed(u.SEED)
    start = s.energy()
    book, bank, labels = load_course(sdata)
    rows = torch.from_numpy(book).cuda()
    roster, data = options.observations(odata)
    na, nb = (
        (len(book) + SIZE - 1) // SIZE,
        (len(roster) + options.SIZE - 1) // options.SIZE,
    )
    n = EPOCHS * (na + nb)
    assert n == a["steps"] + f["steps"] == 18726
    camera = weights.optical(scan).cuda()
    student = weights.reader(ancestor.get(), meta)
    initial = state_id(student)
    assert initial == a["initial"]
    student = student.cuda().train()
    teachers = []
    if arm == "transfer":
        for spec, file in [
            (a, w.W / "whole.safetensors"),
            (f, b.W / "full.safetensors"),
        ]:
            teacher = Model.restore(s.EYE, scan["state"], file, spec["state"]).language
            assert state_id(teacher) == spec["final"]
            assert torch.equal(teacher.directions.cuda(), student.directions)
            assert torch.equal(teacher.marker.cuda(), student.marker)
            teachers.append(teacher.cuda().eval().requires_grad_(False))
    else:
        teachers = [None, None]
    params = list(student.reader.parameters())
    assert len(student.reader.body) == 11 and sum(v.numel() for v in params) == 78364418
    handles = events.regularize(student.reader)
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    # Reset after all model construction. Both main dropout streams are identical.
    torch.cuda.manual_seed(u.SEED)
    masks = torch.Generator(device="cuda").manual_seed(u.SEED + 1)
    legacy = torch.Generator(device="cuda").manual_seed(w.SEED)
    streams = dict(
        span=iter(batches(book, w.SEED)), option=iter(options.batches(roster))
    )
    order = {k: sha256() for k in streams}
    schedule = sha256()
    units = sha256()
    views = Counter()
    course_rows = []
    log, records = [], []
    k = work = cells = 0
    stamp = perf_counter()
    for epoch in range(EPOCHS):
        seen = Counter()
        for kind in tr.mixed_order(na, nb):
            assert student.reader.training
            optim.param_groups[0]["lr"] = rate(k, n)
            optim.zero_grad(set_to_none=True)
            e, ix, *rest = next(streams[kind])
            assert e == epoch
            seen[kind] += len(ix)
            views[kind] += len(ix)
            order[kind].update(np.asarray(ix, dtype="<i8").tobytes())
            schedule.update(bytes([int(kind == "option"), len(ix)]))
            if kind == "span":
                index = torch.from_numpy(ix).cuda()
                g = pack(rows[index], rest[0], legacy)
                with torch.no_grad():
                    v = camera.eye.read(bank[g["offsets"]]) @ student.directions
                    x = torch.where(
                        g["visible"][..., None], v, student.marker[g["marker"]]
                    )
                res = motion(teachers[0], student, x, g, index, labels, masks)
                last_span = (x, g["segment"], g["live"])
            else:
                res = 0
                for group in options.split([roster[i] for i in ix]):
                    units.update(bytes([len(group)]))
                    x, layout, gold = options.prepare(
                        group, "full", camera, student, data
                    )
                    work += layout.work
                    cells += layout.cells
                    res = res + panels(
                        teachers[1],
                        student,
                        x,
                        layout,
                        gold,
                        [r["widths"] for r in group],
                        len(ix),
                        masks,
                    )
                last_option = (x, layout)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            k += 1
            records.append((kind, torch.cat((res, norm.detach()[None]))))
            if k == 1 or k % 150 == 0 or k == n:
                item = logs_at(log, records, k, stamp, views)
                print(
                    arm,
                    k,
                    "of",
                    n,
                    "losses",
                    [
                        (k2, round(item[k2]["primary"], 4), round(item[k2]["extra"], 4))
                        for k2 in sorted(views)
                    ],
                    "s",
                    round(item["elapsed"], 2),
                    "MiB",
                    item["peak"] >> 20,
                    flush=True,
                )
                records.clear()
                views.clear()
        assert seen == {"span": len(book), "option": len(roster)}
        course_rows.append(dict(seen))
    assert all(next(seq, None) is None for seq in streams.values()) and k == n
    assert work == f["padded_work"] and cells == f["observed"]
    assert (
        units.hexdigest() == f["grouping"]
        and checksum(legacy.get_state()) == a["random_final"]
    )
    orders = {k: h.hexdigest() for k, h in order.items()}
    assert orders == {"span": a["order"], "option": f["order"]}
    final_rng = checksum(torch.cuda.get_rng_state())
    for handle in handles:
        handle.remove()

    @torch.inference_mode()
    def probe(net):
        x = net.reader(*last_span)[1].cpu()
        y = network.score(net, *last_option).cpu()
        assert torch.isfinite(x).all() and torch.isfinite(y.max(-1).values).all()
        return x, y

    expected = probe(student.eval())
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
    assert finish == state_id(replica.language)
    actual = probe(replica.language.cuda().eval())
    assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
    total = weights.footprint(student)["saved"] + weights.footprint(camera)["saved"]
    assert total == 85836590
    print(arm, "restored", file_id, total, flush=True)
    u.emit(
        arm,
        t,
        bound,
        screen=screen_pin,
        teachers=([b.WHOLE, u.FULL] if arm == "transfer" else []),
        initial=initial,
        final=finish,
        state=file_id,
        seed=u.SEED,
        sizes=course_rows,
        steps=n,
        order=orders,
        grouping=units.hexdigest(),
        schedule=schedule.hexdigest(),
        random_final=final_rng,
        mask_stream=checksum(masks.get_state()),
        learning_rate=LR,
        dropout=0.1,
        file_bytes=out.stat().st_size,
        total=total,
        trainable=sum(v.numel() for v in params),
        board=s.measure(start),
        replayed=["span", "option"],
        logs=log,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
