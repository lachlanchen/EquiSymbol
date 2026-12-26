"""Train one private writer. Publish only fingerprints and aggregate losses."""

from collections import Counter
import sys
import torch
from safetensors.torch import save, load_file
from research.ink_prediction import learner
from research.inline_glyphs import prepare as fit
from research.reading_rotation import precision
from research.reading_field import study as d
from research.visual_dialogue import (
    blocks,
    learn as base,
    prepare,
    common as c,
    fit as control,
)
from . import study as s, project, learn


def summary(rows):
    keys = "labels pictures pictures_right correct".split()
    return dict(
        steps=len(rows),
        mean_nll_per_answer_token=sum(r["loss"] for r in rows) / len(rows),
        total_nll=sum(r["nll"] for r in rows),
        picture_nll=sum(r["picture_nll"] for r in rows),
        max_norm=max(r["grad_norm"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in keys},
    )


def run(net, mode, cache, spec, check, stamp, start):
    seq, order = project.order(cache.turns)
    assert order == spec["order"]
    writer, op = learn.fresh(net, mode)
    assert base.digest(writer.state_dict()) == check["initial"]
    checkpoint = s.W / f"{mode}.continuation"
    rows, attempts = (
        control.restore(writer, op, checkpoint, stamp)
        if checkpoint.exists()
        else ([], [])
    )
    attempts.append(dict(resumed=len(rows), cost=None))
    t = d.NOW()
    for i, event in zip(range(0, len(seq), blocks.STRIDE), spec["blocks"], strict=True):
        if i < len(rows):
            continue
        groups = seq[i : i + blocks.STRIDE]
        with blocks.reader(s.CACHE / blocks.file(i), event["block"], i, groups) as fd:
            for j, split in enumerate(groups, i):
                row = learn.step(
                    net, writer, op, learn.group(fd, j, cache.turns, split, net), j + 1
                )
                if not j and (
                    row != check["first"]
                    or base.digest(writer.state_dict()) != check["terminal"]
                ):
                    raise ArithmeticError("Mismatched first step")
                rows.append(row)
                if not j or len(rows) % 16 == 0:
                    print(
                        mode,
                        len(rows),
                        "loss",
                        round(row["loss"], 4),
                        "elapsed",
                        round(d.NOW() - t, 2),
                        "peak_MiB",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
        if len(rows) % control.BEAT == 0:
            attempts[-1]["cost"] = c.cost(start)
            control.checkpoint(writer, op, rows, attempts, checkpoint, stamp)
    elapsed = d.NOW() - t
    assert len(rows) == 768 and all(
        a.grad is None and not a.requires_grad for a in net.parameters()
    )
    stat = summary(rows)
    counts = fit.summary(cache.turns)
    assert (
        stat["labels"] == counts["typed"] + counts["photo"] + counts["end"]
        and stat["pictures"] == counts["photo"]
    )
    path = s.weights(mode)
    terminal = base.digest(writer.state_dict())
    digest = c.install(path, lambda f: f.write(save(writer.state_dict())))
    assert base.digest(load_file(path)) == terminal
    ledger = c.rows(s.W / f"{mode}.jsonl.gz", rows)
    return dict(
        weights=digest,
        terminal=terminal,
        bytes=path.stat().st_size,
        ledger=ledger,
        progress=attempts,
        totals=stat,
        training_s=elapsed,
        blocks=[summary(rows[i : i + 128]) for i in range(0, len(rows), 128)],
        counts=counts,
        domains=Counter(r["pool"] for r in cache.turns),
    )


def main(mode, pin):
    precision.fixed()
    stage = "fit-" + mode
    start = s.begin(stage, True)
    test = s.read("trial", pin)
    spec = s.read("prefix", test["prefix"])
    bound = test["bindings"] | s.bind(s.path("trial"), s.R / "fit.py")
    stamp = c.digest(c.orjson.dumps([mode, bound], option=c.orjson.OPT_SORT_KEYS))
    assert not s.weights(mode).exists()
    check = test["checks"][mode]
    assert check["discarded"] and check["identical"]
    gpu = {}
    with fit.Data(s.PLANES) as cache, d.restore("8b", gpu) as (net, proc):
        prepare.address(proc)
        resident = learner.suffix_only(net)
        assert resident == test["resident"]
        data = run(net, mode, cache, spec, check, stamp, start)
    s.publish(
        stage,
        start,
        bound,
        mode=mode,
        order=test["order"],
        gpu=gpu,
        trial=pin,
        stamp=stamp,
        trainable=check["trainable"],
        resident=resident,
        prefix=test["prefix"],
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
