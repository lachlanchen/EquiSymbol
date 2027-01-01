"""Matched English-to-Chinese learning with one scheduled damaged impression per row."""

from __future__ import annotations
from contextlib import nullcontext
from math import cos, pi
import sys
import time

import numpy as np
from safetensors.torch import save, load_file
import torch
import torch.nn.functional as F

from equisymbol.ink_translation import model as net
from . import course, initialize, parity, book, study as s
from .study import c

LR = (0.00015, 0.00045)
SMOOTH = 0.05
WEIGHT = 0.2
DECAY = 0.01
CLIP = 1.0
STATS = ("smoothed", "prediction", "objective", "norm", "visible", "accuracy", "lr")
ADVANCE = 192


def state_path(arm):
    assert arm in s.ARMS
    return arm + ".safetensors"


def log_path(arm):
    assert arm in s.ARMS
    return arm + ".jsonl.gz"


def pack(items, device):
    n = len(items)
    # The largest symbol index is < 32,768. High words of corpus indices
    # are provenance, outside every projection below.
    base = np.asarray(items).view("<i2").reshape(n, -1)
    compact = np.concatenate([base[:, 0:312], base[:, 312:319]], axis=1)
    assert compact.shape == (n, 319) and int(compact.min()) >= 0
    result = torch.from_numpy(compact).to(device)
    del compact
    return result


def inputs(data, keys, x, y, changed):
    block = data.index_select(0, keys)
    plain = block[:, :x].long()
    damaged = block[:, 96 : 96 + x].long()
    output = block[:, 192 : 192 + y].long()
    source = plain.clone()
    source.index_copy_(0, changed, damaged.index_select(0, changed))
    # The leading begin action is the sole model input for the first output.
    history = F.pad(output[:, :-1], (1, 0))
    meta = block[:, 315:319].index_select(0, changed).long()
    return source, history, output, plain.index_select(0, changed), meta


def rate(step, total):
    assert 1 <= step <= total
    warm = max(1, round(total * 0.05))
    if step <= warm:
        return step / warm
    return 0.55 + 0.45 * cos(pi * (step - warm) / (total - warm))


def setup(model, device):
    tables = {id(mod.weight) for mod in (model.encoder.embed, model.decoder.embed)}
    tables.add(id(model.bias))
    full = [q for q in model.parameters() if q.requires_grad]
    groups = [
        dict(params=[q for q in full if (id(q) in tables) == flag], lr=lr)
        for flag, lr in zip((False, True), LR)
    ]
    assert len(groups[1]["params"]) == 3 and len(full) == sum(
        len(g["params"]) for g in groups
    )
    return torch.optim.AdamW(
        groups,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=DECAY,
        fused=(device == "cuda"),
    )


def precision(use):
    return torch.autocast("cuda", dtype=torch.bfloat16) if use else nullcontext()


def teach(model, teacher, optim, data, keys, bad, p, q, ratio, *, use=True):
    optim.zero_grad(set_to_none=True)
    for lr, group in zip(LR, optim.param_groups, strict=True):
        group["lr"] = ratio * lr
    x, history, label, pristine, pairs = inputs(data, keys, p, q, bad)
    with precision(use):
        before = None
        if teacher is not None and bad.numel():
            with torch.no_grad():
                before = teacher(pristine, pristine.ne(0)[:, None, None, :])
        logits, after = model(x, history)
        actions = logits[:, :, 1:].reshape(-1, logits.size(-1) - 1)
        gold = label.flatten() - 1
        token = F.cross_entropy(actions, gold, ignore_index=-1, label_smoothing=SMOOTH)
        penalty = token.new_zeros(())
        if before is not None:
            penalty = net.repair_loss(after.index_select(0, bad), before, pairs)
        objective = token + WEIGHT * penalty
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, foreach=True)
    optim.step()
    with torch.no_grad():
        accuracy = (actions.argmax(-1) == gold).sum()
        return torch.stack(
            [
                token,
                penalty,
                objective,
                norm,
                gold.ge(0).sum(),
                accuracy,
                token.new_tensor(ratio),
            ]
        ).float()


def orderplan(receipt):
    plan = c.read(s.file(receipt, course.PARTS))
    order = np.memmap(s.file(receipt, course.INDEX), mode="r", dtype="<u4")
    assert (
        len(order) == receipt["exposures"]
        and len(plan["batches"]) == receipt["updates"]
    )
    assert len(plan["calibration"]) == receipt["calibration"]
    return order, plan


def slices(order, plan, retained):
    offsets = 0
    uses = np.zeros(retained, np.int32)
    for i, (epoch, offset, size, x, y) in enumerate(plan["batches"], 1):
        assert (
            epoch in range(course.EPOCHS)
            and x <= 96
            and y <= 120
            and size * max(x, y) <= course.LIMIT
        )
        assert offset == offsets and size > 0
        ids = order[offset : offset + size]
        assert int(ids.max()) < retained
        where = np.flatnonzero(ids % 3 == epoch)
        uses[ids] += 1 << epoch
        offsets += size
        yield i, epoch, offset, size, x, y, where
    assert offsets == len(order)
    assert np.array_equal(uses, np.where(np.arange(retained) % 1024, 7, 0))


def stats(panel, lo, hi, elapsed):
    vals = panel[lo:hi].double().cpu().numpy()
    assert vals.shape == (hi - lo, len(STATS)) and np.isfinite(vals).all()
    a, b, d, n, q, u, lr = vals.T
    num = int(q.sum())
    return dict(
        first=lo + 1,
        last=hi,
        targets=num,
        smoothed=float(q @ a / num),
        right=int(u.sum()),
        mean_objective=float(d.mean()),
        predictive=float(b.mean()),
        maximum_norm=float(n.max()),
        lr=float(lr[-1]),
        seconds=elapsed,
    )


def learn(doc, device, model, teacher, order, plan, data):
    size = doc["updates"]
    opt = setup(model, device)
    model.train()
    assert teacher is None or (
        not teacher.training and not any(t.requires_grad for t in teacher.parameters())
    )
    sequence = torch.from_numpy(order.astype("int64")).to(device)
    panel = torch.empty((size, len(STATS)), dtype=torch.float32, device=device)
    start = time.monotonic()
    bad_all = 0
    lo = 0
    trajectory = []
    for step, epoch, index, m, p, q, changed in slices(order, plan, doc["retained"]):
        keys = sequence[index : index + m]
        altered = torch.from_numpy(changed).to(device)
        bad_all += len(changed)
        panel[step - 1] = teach(
            model,
            teacher,
            opt,
            data,
            keys,
            altered,
            p,
            q,
            rate(step, size),
            use=(device == "cuda"),
        )
        if step % ADVANCE == 0 or step == size:
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            last = stats(panel, lo, step, elapsed)
            trajectory.append(last)
            print(
                "learn",
                epoch,
                step,
                size,
                index + m,
                round(last["smoothed"], 4),
                round(last["predictive"], 5),
                round(last["right"] / last["targets"], 4),
                round(elapsed, 1),
                flush=True,
            )
            assert elapsed < 174 * 60
            lo = step
    final = stats(panel, 0, size, time.monotonic() - start)
    assert final["targets"] == doc["targets"] and bad_all == doc["train"]
    if teacher is None:
        assert final["predictive"] == 0.0
    return final, trajectory, panel.cpu().tolist()


@torch.no_grad()
def validate(model, data, calibration):
    sums = torch.zeros(4, dtype=torch.float64, device=data.device)
    model.eval()
    for lo in range(0, len(calibration), 32):
        batch = calibration[lo : lo + 32]
        key = torch.tensor(batch, dtype=torch.long, device=data.device)
        x, prefix, z, _, _ = inputs(data, key, 96, 120, key[:0])
        truth = z.reshape(-1) - 1
        out, _ = model(x, prefix)
        score = out[:, :, 1:].flatten(0, 1).float()
        nll = F.cross_entropy(score, truth, ignore_index=-1, reduction="sum")
        right = score.argmax(-1) == truth
        sums += torch.stack(
            [
                nll,
                truth.ge(0).sum(),
                right.sum(),
                (right | (truth < 0)).view(len(batch), -1).all(1).sum(),
            ]
        ).double()
    loss, num, hits, all_hits = sums.cpu().tolist()
    assert np.isfinite(loss) and num > 0
    return dict(
        rows=len(calibration),
        targets=int(num),
        correct=int(hits),
        all_correct=int(all_hits),
        nats=loss / num,
    )


def updates(rows, plan):
    for i, ((epoch, offset, size, x, y), measures) in enumerate(
        zip(plan["batches"], rows, strict=True), 1
    ):
        yield dict(
            update=i,
            epoch=epoch,
            offset=offset,
            size=size,
            x=x,
            y=y,
            **dict(zip(STATS, measures, strict=True)),
        )


def main(arm, pin, parent=None):
    assert arm in s.ARMS and (parent is None) == (arm == "write")
    t, b = s.begin(
        arm,
        s.R / "train.py",
        s.R / "course.py",
        s.R / "book.py",
        s.E / "model.py",
        s.R / "parity.py",
        s.R / "initialize.py",
        c.check(s.path("parity"), pin),
        gpu=True,
    )
    parity_run = s.read("parity", pin)
    survey = s.read("course", parity_run["course"])
    table = c.read(s.file(s.read("book", survey["book"]), book.FILE))
    order, plan = orderplan(survey)
    old = s.read("write", parent) if parent else None
    if old:
        assert old["parity"] == pin and old["course"] == parity_run["course"]
        s.file(old, state_path("write"))
    start = s.earlier.energy.energy()
    torch.manual_seed(s.SEED)
    assert torch.cuda.is_bf16_supported()
    archive = initialize.weights()
    model = initialize.restore(table, state=archive)
    teacher = (
        initialize.restore(table, anchor=True, state=archive)
        if arm == "predict"
        else None
    )
    del archive
    initial = parity.checksum(model)
    assert initial == parity_run["initial"]
    if teacher is not None:
        assert parity.checksum(teacher) == parity_run["anchor"]
        teacher.cuda()
    model.cuda()
    data = pack(course.open_data(survey), "cuda")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == parity_run["new_trainable"]
    print("training", arm, params, survey["updates"], len(data), flush=True)
    torch.manual_seed(s.SEED + 4)
    final, trajectory, rows = learn(survey, "cuda", model, teacher, order, plan, data)
    check = validate(model, data, plan["calibration"])
    model.cpu()
    assert all(torch.isfinite(q).all() for q in model.parameters())
    files = {
        state_path(arm): c.install(
            s.W / state_path(arm), lambda f: f.write(save(model.state_dict()))
        ),
        log_path(arm): c.rows(s.W / log_path(arm), updates(rows, plan)),
    }
    terminal = parity.checksum(model)
    assert terminal != initial
    replay = net.Writer(len(table["source"]), len(table["target"]))
    replay.load_state_dict(
        load_file(s.file(dict(files=files), state_path(arm)).as_posix()), strict=True
    )
    assert parity.checksum(replay) == terminal
    if old:
        assert (
            initial == old["initial"]
            and terminal != old["terminal"]
            and old["plan"] == survey["files"][course.PARTS]
        )
    print("terminal", final, check, flush=True)
    s.finish(
        arm,
        t,
        b,
        board=start,
        parity=pin,
        course=parity_run["course"],
        book=survey["book"],
        inputs=parity_run["inputs"],
        predecessor=parent,
        initial=initial,
        terminal=terminal,
        seed=s.SEED + 4,
        plan=survey["files"][course.PARTS],
        order=survey["files"][course.INDEX],
        params=params,
        lr=LR,
        adamw_betas=[0.9, 0.98],
        decay=DECAY,
        smoothing=SMOOTH,
        predictive=WEIGHT if old else 0.0,
        clip=CLIP,
        torch=torch.__version__,
        training=final,
        trajectory=trajectory,
        calibration=check,
        files=files,
        archive_size=(s.W / state_path(arm)).stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
