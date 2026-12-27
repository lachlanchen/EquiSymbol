"""Teach a null event without a new classifier or a change in decoding coordinates."""

from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save, load_file
from equisymbol.ink_span import context as ctx, eye
from research.ink_span import weights
from research.ink_span.fit import state_id, rate, batches, pack, LR, EPOCHS, SIZE
from research.whole_intervals.events import regularize, event, log_partition
from . import study as task
from .course import STORE
from .study import s, c, w


def loss(endpoint, valid, labels, cap=128):
    z = endpoint.masked_fill(~valid[..., None], -torch.inf)
    left = valid.long().argmax(1)
    real, positive = event(z, labels, left)
    background = endpoint[:, 0].sum(-1)
    norm = torch.logaddexp(log_partition(z, cap), background)
    target = torch.where(positive, real, background)
    regret = norm - target
    objective = regret.mean() * 0.5
    with torch.no_grad():
        stats = torch.stack(
            (
                regret.sum(),
                (regret * positive).sum(),
                positive.sum(),
                (real > background).sum(),
                (torch.exp(background - norm)).sum(),
            )
        )
    return objective, stats


def load_course(d):
    with np.load(
        c.check(STORE / "addresses.npz", d["files"]["addresses.npz"]),
        allow_pickle=False,
    ) as data:
        book = data["views"]
        gold = data["gold"]
        assert np.array_equal((gold[:, 0, 0] < 0), data["empty"])
        assert data["empty"].sum() == d["negative_photos"]
        labels = torch.from_numpy(gold).long().cuda()
    path = c.check(STORE / "queries.bin", d["files"]["queries.bin"])
    assert len(book) == d["views"] and d["positions"] == sum(book[:, 3] + book[:, 4])
    assert path.stat().st_size == d["positions"] * eye.DIM * 2
    # Transfer by contiguous chunks to keep resident host memory bounded.
    queries = torch.empty((d["positions"], eye.DIM), dtype=torch.float16, device="cuda")
    with open(path, "rb") as stream:
        for batch in queries.split(262144):
            x = np.fromfile(stream, dtype="<f2", count=batch.numel())
            batch.copy_(torch.from_numpy(x.reshape(-1, eye.DIM)))
        assert stream.read(1) == b""
    return book, queries, labels


def main(pin, check):
    mode = "fit"
    t, b = task.begin(
        mode,
        task.R / "fit.py",
        task.R / "course.py",
        task.path("course"),
        w.path("whole"),
        w.R / "events.py",
        s.R / "fit.py",
        s.R / "weights.py",
        s.R / "alphabet.py",
        s.S / "eye.py",
        s.S / "context.py",
        s.EYE,
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    receipt = task.read("course", pin)
    checkup = w.read("whole", check)
    assert checkup["course"] == receipt["previous"] and checkup["total"] == 85836590
    scan = s.load("scan", receipt["scan"])
    meta = s.load("alphabet", scan["alphabet"])
    out = task.W / (mode + ".safetensors")
    assert not out.exists()
    seed = task.SEED
    torch.manual_seed(seed)
    start = s.energy()
    book, queries, labels = load_course(receipt)
    roster = torch.from_numpy(book).cuda()
    camera = weights.optical(scan).cuda()
    state = load_file(c.check(w.W / "whole.safetensors", checkup["state"]))
    with torch.device("meta"):
        student = ctx.Reader(meta["n"])
    student.load_state_dict(state, assign=True)
    handles = regularize(student.reader)
    initial = state_id(student)
    assert initial == checkup["final"]
    student = student.cuda().train()
    del state
    params = list(student.reader.parameters())
    optim = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.01, fused=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    n = EPOCHS * ((len(book) + SIZE - 1) // SIZE)
    epoch_count = [0] * EPOCHS
    order = sha256()
    trace = []
    log = []
    stamp = perf_counter()
    for k, (epoch, ix, width) in enumerate(batches(book, seed)):
        optim.param_groups[0]["lr"] = rate(k, n) * (1e-5 / LR)
        epoch_count[epoch] += len(ix)
        order.update(np.asarray(ix, dtype="<i8").tobytes())
        index = torch.from_numpy(ix).cuda()
        g = pack(roster[index], width, generator)
        with torch.no_grad():
            v = camera.eye.read(queries[g["offsets"]]) @ student.directions
            x = torch.where(g["visible"][..., None], v, student.marker[g["marker"]])
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, endpoint = student.reader(x, g["segment"], g["live"])
        objective, info = loss(endpoint, g["valid"], labels[index])
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        trace.append(torch.cat((info, norm.detach()[None])))
        if k == 0 or (k + 1) % 100 == 0 or k + 1 == n:
            vals = torch.stack(trace).float().cpu()
            if not torch.isfinite(vals).all():
                raise ArithmeticError("Nonfinite loss or gradient")
            rec = dict(
                step=k + 1,
                epoch=epoch + 1,
                elapsed=perf_counter() - stamp,
                updates=len(vals),
                nll=float(vals[:, 0].sum()),
                positive_nll=float(vals[:, 1].sum()),
                positives=int(vals[:, 2].sum()),
                positive_target_outranks_empty=int(vals[:, 3].sum()),
                empty_mass=float(vals[:, 4].sum()),
                max_norm=float(vals[:, 5].max()),
            )
            log.append(rec)
            print(
                mode,
                k + 1,
                "of",
                n,
                "nats",
                round(rec["nll"], 2),
                "elapsed",
                round(rec["elapsed"], 2),
                "MiB",
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
            trace = []
    for handle in handles:
        handle.remove()
    assert k + 1 == n and epoch_count == [len(book)] * EPOCHS
    student = student.eval()
    with torch.inference_mode():
        prediction = student.reader(x, g["segment"], g["live"])[1].cpu()
    student = student.cpu()
    finish = state_id(student)
    assert finish != initial
    record = c.install(
        out,
        lambda f: f.write(
            save({k: v.contiguous() for k, v in student.state_dict().items()})
        ),
    )
    with torch.device("meta"):
        replica = ctx.Reader(meta["n"])
    replica.load_state_dict(load_file(out), assign=True)
    assert finish == state_id(replica)
    with torch.inference_mode():
        replay = replica.cuda().eval().reader(x, g["segment"], g["live"])[1].cpu()
    assert torch.equal(prediction, replay)
    print("restored", mode, record, weights.footprint(student), flush=True)
    task.emit(
        mode,
        t,
        b,
        course=pin,
        state=record,
        initial=initial,
        final=finish,
        order=order.hexdigest(),
        random_final=sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),
        seed=seed,
        steps=n,
        sizes=epoch_count,
        learning_rate=1e-5,
        ancestor=check,
        competition_weight=0.0,
        dropout=0.1,
        dropout_final=c.digest(torch.cuda.get_rng_state().cpu().numpy().tobytes()),
        device=s.measure(start),
        file_bytes=out.stat().st_size,
        context=weights.footprint(student),
        optical=weights.footprint(camera),
        total=weights.footprint(student)["saved"] + weights.footprint(camera)["saved"],
        trainable=sum(x.numel() for x in params),
        logs=log,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
