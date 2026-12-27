"""Sequential specialists versus one schedule with or without address prediction."""

from collections import Counter
from hashlib import sha256
from fractions import Fraction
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
from research.whole_intervals import events
from research.whole_intervals.fit import load_course
from research.branch_reading import fit as options
from research.united_reading.fit import motion, panels, logs_at, checksum
from . import study as a
from .study import s, b, w, c, u
from .inversion import infer


def observations(receipt):
    roster = list(c.consume(a.W / "manifest.gz", receipt["files"]["manifest.gz"]))
    path = c.check(a.W / "eye.f32", receipt["files"]["eye.f32"])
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


def paired(keep1, keep2):
    return infer(keep1, keep2)


def soft(roster, receipt, arm):
    """Key the external teacher by object, never by student batch order."""
    assert arm in a.STUDENTS
    part = a.read("pilot", receipt["prefix"])
    rows = list(c.consume(a.W / "pilot.gz", part["file"])) + list(
        c.consume(a.W / "teacher.gz", receipt["file"])
    )
    assert len(rows) == len(set(r["id"] for r in rows)) == receipt["covered"]
    assert all(
        r["sheets"][0]["order"] == [0, 1, 2, 3]
        and r["sheets"][1]["order"] == [3, 0, 1, 2]
        for r in rows
    )
    base, offset = np.array(
        [[v["scores"] for v in row["sheets"][:2]] for row in rows], np.float64
    ).transpose(1, 0, 2)
    results = paired(base, offset)
    master = list(
        c.consume(
            a.W / "train.gz", a.read("roster", receipt["roster"])["files"]["train.gz"]
        )
    )
    assert [q["id"] for q in rows] == [r["id"] for r in master[: len(rows)]]
    match = {r["id"]: j for j, r in enumerate(rows)}
    gold = {r["id"]: r["index"] for r in master}
    seen = 0
    bank = np.zeros((len(rows) + 1, 4), np.float32)
    if arm != "labels":
        bank[1:] = results[arm]
    for r in roster:
        assert r["choice"] == gold[r["id"]] and len(r["widths"]) == 6
        r["annotation"] = match.get(r["id"], -1) + 1
        seen += int(r["annotation"] > 0)
    return torch.from_numpy(bank).cuda(), seen


def choice(student, x, layout, gold, n, teacher, picks):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = network.score(student, x, layout)
    assert z.shape == (len(gold), 4)
    primary = F.cross_entropy(z, gold, reduction="sum")
    aux = primary.new_zeros(())
    if teacher is not None:
        ix = torch.as_tensor(picks, device=z.device, dtype=torch.long)
        q = F.softmax(teacher[ix] / 2, dim=1)
        kl = F.kl_div(F.log_softmax(z / 2, dim=1), q, reduction="none").sum(dim=1)
        aux = kl.masked_fill(ix == 0, 0).sum()
    ((primary + aux) / n).backward()
    hits = (z.detach().argmax(1) == gold).sum()
    return torch.stack(
        (primary.detach(), aux.detach(), hits.float(), aux.detach().new_zeros(()))
    )


def old_batches(seq, n):
    pages = [next(seq) for _ in range(n)]
    assert all(r[0] == 0 for r in pages) and next(seq)[0] == 1
    return [pages[i::3] for i in range(3)]


def mix(parts):
    """The final batches of the three schedules have equal fractional time."""
    return [
        (kind, item)
        for _, _, kind, item in sorted(
            (Fraction(i + 1, len(rows)), priority, kind, item)
            for priority, (kind, rows) in enumerate(parts.items())
            for i, item in enumerate(rows)
        )
    ]


def course(book, roster, logic):
    span = old_batches(iter(batches(book, w.SEED)), (len(book) + SIZE - 1) // SIZE)
    branch = old_batches(iter(options.batches(roster)), (len(roster) + 7) // 8)
    logi = [[] for _ in range(3)]
    for rec in options.batches(logic, seed=a.SEED):
        logi[rec[0]].append(rec)
    for epoch in range(3):
        yield mix(dict(span=span[epoch], option=branch[epoch], logic=logi[epoch]))


def main(arm, old_state, teacher_pin):
    assert arm in a.STUDENTS
    t, bound = a.begin(
        arm,
        a.R / "fit.py",
        a.R / "inversion.py",
        a.A / "proof.json",
        a.path("roster"),
        a.path("course"),
        a.path("pilot"),
        a.path("teacher"),
        u.R / "fit.py",
        u.R / "transfer.py",
        u.path("transfer"),
        b.path("course"),
        b.R / "fit.py",
        w.path("course"),
        w.R / "fit.py",
        w.R / "events.py",
        s.R / "fit.py",
        *b.model_files(),
        s.file("scan"),
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    td = a.read("teacher", teacher_pin)
    old = u.read("transfer", old_state)
    oi = b.read("course", u.OPTION)
    si = w.read("course", u.SPAN)
    li = a.read("course", td["course"])
    assert oi["scan"] == si["scan"] == li["scan"] == w.OPTICS
    assert td["roster"] == li["roster"] and old["steps"] == 18726
    assert (SIZE, options.SIZE, EPOCHS, options.PASSES, LR) == (16, 8, 3, 3, 2e-5)
    out = a.W / (arm + ".safetensors")
    assert not out.exists()
    torch.manual_seed(a.SEED)
    start = s.energy()
    scan = b.optical()
    book, bank, labels = load_course(si)
    rows = torch.from_numpy(book).cuda()
    roster, data = options.observations(oi)
    logic, ld = observations(li)
    annotations, covered = soft(logic, td, arm)
    passes = list(course(book, roster, logic))
    n = sum(map(len, passes))
    assert n == 18726 // 3 + 3 * ((len(logic) + 7) // 8)
    base = Model.restore(
        s.EYE, scan["state"], u.W / "transfer.safetensors", old["state"]
    )
    student = base.language
    initial = state_id(student)
    assert initial == old["final"]
    camera = base.optical.cuda().eval()
    from copy import deepcopy

    teacher = deepcopy(student).cuda().eval().requires_grad_(False)
    student = student.cuda().train()
    student.reader.requires_grad_(True)
    params = list(student.reader.parameters())
    assert sum(v.numel() for v in params) == 78364418
    handles = events.regularize(student.reader)
    optim = torch.optim.AdamW(params, lr=LR / 2, weight_decay=0.01, fused=True)
    torch.cuda.manual_seed(a.SEED)
    masks = torch.Generator(device="cuda").manual_seed(a.SEED + 1)
    legacy = torch.Generator(device="cuda").manual_seed(w.SEED)
    order = {k: sha256() for k in ["span", "option", "logic"]}
    schedule = sha256()
    units = sha256()
    views = Counter()
    course_rows = []
    log, records = [], []
    k = work = cells = actual = 0
    stamp = perf_counter()
    for epoch, current in enumerate(passes):
        seen = Counter()
        for kind, (e, ix, *rest) in current:
            assert e == (epoch if kind == "logic" else 0)
            assert student.reader.training
            optim.param_groups[0]["lr"] = rate(k, n) * 0.5
            optim.zero_grad(set_to_none=True)
            seen[kind] += len(ix)
            views[kind] += len(ix)
            order[kind].update(np.asarray(ix, dtype="<i8").tobytes())
            schedule.update(bytes([list(order).index(kind), len(ix)]))
            if kind == "span":
                index = torch.from_numpy(ix).cuda()
                g = pack(rows[index], rest[0], legacy)
                with torch.no_grad():
                    v = camera.eye.read(bank[g["offsets"]]) @ student.directions
                    x = torch.where(
                        g["visible"][..., None], v, student.marker[g["marker"]]
                    )
                res = motion(teacher, student, x, g, index, labels, masks)
                last_span = (x, g["segment"], g["live"])
            else:
                res = 0
                pool, table = (roster, data) if kind == "option" else (logic, ld)
                for group in options.split([pool[i] for i in ix]):
                    units.update(bytes([len(group)]))
                    x, layout, gold = options.prepare(
                        group, "full", camera, student, table
                    )
                    cells += layout.cells
                    work += layout.work
                    if kind == "logic":
                        ids = [r["annotation"] for r in group]
                        actual += sum(i > 0 for i in ids)
                        res = res + choice(
                            student,
                            x,
                            layout,
                            gold,
                            len(ix),
                            None if arm == "labels" else annotations,
                            ids,
                        )
                    else:
                        res = res + panels(
                            teacher,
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
        assert seen["logic"] == len(logic)
        course_rows.append(dict(seen))
    assert k == n and actual == 3 * covered
    assert sum(q["span"] for q in course_rows) == len(book)
    assert sum(q["option"] for q in course_rows) == len(roster)
    orders = {kind: obj.hexdigest() for kind, obj in order.items()}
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

    a.emit(
        arm,
        t,
        bound,
        teacher=teacher_pin,
        prior=old_state,
        logic=li["images"],
        covered=covered,
        distilled=actual if arm != "labels" else 0,
        initial=initial,
        final=finish,
        state=file_id,
        seed=a.SEED,
        sizes=course_rows,
        steps=n,
        order=orders,
        grouping=units.hexdigest(),
        schedule=schedule.hexdigest(),
        random_final=final_rng,
        mask_stream=checksum(masks.get_state()),
        learning_rate=LR / 2,
        dropout=0.1,
        file_bytes=out.stat().st_size,
        total=total,
        trainable=sum(v.numel() for v in params),
        observed=cells,
        padded_work=work,
        board=s.measure(start),
        replayed=["span", "option", "logic"],
        logs=log,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
