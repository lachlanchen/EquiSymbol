"""Continue one reader on complete pairs, with a common order and initialization."""

import math
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save
from research.open_reading import reader, study as old
from research.visual_phrases import learning as opt
from . import course, study as s
from .study import c

PASSES = 3
BATCH = 12
WEIGHTS = {k: k + ".safetensors" for k in course.MODES}


def batches(n):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    for _ in range(PASSES):
        order = rng.permutation(n).astype("<i4")
        yield [order[j : j + BATCH] for j in range(0, n, BATCH)]


def minibatch(engine, pairs, indices, device="cuda"):
    examples = [v for k in indices for v in pairs[k]]
    x = engine.batch([r for r, _ in examples], device)
    gold = torch.tensor([[g] for _, g in examples], dtype=torch.long, device=device)
    return x, gold, len(indices)


def restore(reader_file, source, expected):
    weights = load_file(reader_file)
    model = reader.deep(len(weights["book.codes"]))
    model.load_state_dict(weights, strict=True)
    assert reader.code(model) == expected and model.inventory() == source["inventory"]
    return model


def main(kind, pin):
    assert kind in course.MODES
    t, b = s.begin(
        kind,
        *course.SOURCES,
        s.R / "fit.py",
        s.path("course"),
        "research/ink_span/study.py",
        "tests/test_reading_marks_fit.py",
        gpu=True,
    )
    board = old.energy.energy()
    data = s.read("course", pin)
    engine, source = course.materials()
    assert data["initial"] == source["terminal"] and data["parent"] == s.PARENT
    with np.load(s.file(data, course.FILES[kind]), allow_pickle=False) as disk:
        pairs = course.load_paired(disk)
    assert len(pairs) == data["pairs"]
    net = restore(old.file(source, reader.WEIGHTS), source, data["initial"])
    codes = net.book.codes.cpu().clone()
    net.cuda().train()
    assert all(x.requires_grad for x in net.parameters())
    adam = opt.optimizer(net)
    for group in adam.param_groups:
        group["peak"] *= 0.5
    steps = PASSES * math.ceil(len(pairs) / BATCH)
    torch.manual_seed(s.SEED)
    start = perf_counter()
    epochs = []
    cursor = 0
    seen = []
    for i, seq in enumerate(batches(len(pairs))):
        order = np.concatenate(seq)
        assert np.array_equal(np.sort(order), np.arange(len(pairs)))
        seen.append(c.digest(order.tobytes()))
        totals = torch.zeros(len(opt.FIELDS), device="cuda", dtype=torch.float64)
        for j, ids in enumerate(seq, 1):
            cursor += 1
            batch = minibatch(engine, pairs, ids)
            totals.add_(opt.train(net, adam, batch, cursor, steps, 0.0))
            if cursor % 100 == 0 or j == len(seq):
                obs = opt.totals(totals.cpu(), j)
                print(
                    kind,
                    cursor,
                    steps,
                    round(obs["loss"], 4),
                    round(obs["both"] / obs["pairs"], 4),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        assert obs["questions"] == data["examples"] and obs["pairs"] == len(pairs)
        epochs.append(obs)
    torch.cuda.synchronize()
    wall = perf_counter() - start
    assert cursor == steps
    final = reader.code(net)
    assert final != data["initial"] and torch.equal(codes, net.book.codes.cpu())
    raw = save({k: x.detach().cpu().contiguous() for k, x in net.state_dict().items()})
    output = WEIGHTS[kind]
    path = s.W / output
    files = {output: c.install(path, lambda f: f.write(raw))}
    restore(s.file(dict(files=files), output), source, final)
    replay = reader.reload(
        net, path.read_bytes(), minibatch(engine, pairs, [0, len(pairs) - 1])
    )
    s.finish(
        kind,
        t,
        b,
        board=board,
        course=pin,
        files=files,
        initial=data["initial"],
        parent=s.PARENT,
        codes=c.digest(codes.numpy().tobytes()),
        inventory=net.inventory(),
        terminal=final,
        replay=replay,
        optimizer=dict(
            peak=opt.NEW / 2,
            tune=opt.TUNE / 2,
            pair=opt.PAIR,
            batch=BATCH,
            torch=str(torch.__version__),
        ),
        seed=s.SEED,
        orders=seen,
        epochs=epochs,
        steps=steps,
        examples=data["examples"] * PASSES,
        training_s=wall,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
