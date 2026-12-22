"""Replay the unadapted blocks, accumulate sufficient statistics, discard states."""

from collections import Counter
import sys
from time import perf_counter

import torch
from safetensors.torch import save, load_file

from research.visual_dialogue import blocks, common as c, learn, prepare
from research.reading_field import study as device
from research.ink_prediction import bank, learner, study as old
from equisymbol.visual_dialogue import network, prompt
from . import moments, study as s


@torch.inference_mode()
def collect(net, turns, spec, pre):
    gpu = net.lm_head.weight.device
    sequence, stats = learner.order(turns)
    if stats != spec["order"]:
        raise ValueError("Training history changed")
    resident = learner.suffix_only(net)
    assert net.lm_head.weight.shape == (learner.LOGITS, learner.WIDTH)
    start = perf_counter()
    observed = moments.Moments(learner.WIDTH, prompt.PAD + 2, gpu)
    items = 0
    stamps = []
    for index, rec in zip(
        range(0, len(sequence), blocks.STRIDE), spec["blocks"], strict=True
    ):
        batch = sequence[index : index + blocks.STRIDE]
        with blocks.reader(
            bank.CACHE / blocks.file(index), rec["block"], index, batch
        ) as fd:
            for i, subgroups in enumerate(batch, index):
                for j, ids in enumerate(subgroups):
                    features, pos, teacher, starts, y = bank.load(
                        fd, turns, i, j, ids, gpu
                    )
                    visual = network.complete(net.model, features, pos)
                    x, actions, wt = learner.select(visual, starts, y)
                    del features, pos, visual
                    observed.add(x, teacher, wt, actions)
                    items += len(starts)
        if index == 0 or (index + len(batch)) % 64 == 0:
            torch.cuda.synchronize()
            stamp = dict(
                steps=index + len(batch),
                answers=items,
                sites=observed.sites + observed.stored,
                elapsed_s=perf_counter() - start,
                peak=torch.cuda.max_memory_allocated(),
            )
            print(stamp, flush=True)
            stamps.append(stamp)
    data, book = observed.close()
    del observed
    if not (
        items == 32768
        and book["sites"] == 589192
        and abs(book["weight"] - items) < 1e-7
    ):
        raise ValueError("Incomplete training answers")
    # Independently recount action multiplicities and stop addresses on CPU.
    votes = Counter(x for r in turns for x in r["y"][:-1])
    votes[prompt.PAD + 1] += len(turns)
    if any(k >= prompt.PAD for k in votes if k != prompt.PAD + 1) or any(
        r["y"][-1] != prompt.END for r in turns
    ):
        raise ValueError("Unexpected label address")
    assert [votes.get(i, 0) for i in range(prompt.PAD + 2)] == data["counts"].tolist()
    torch.cuda.synchronize()
    end = perf_counter()
    levels = learner.hierarchy("ink", gpu)
    assert learner.describe(levels) == pre["groups"]["ink"]
    keys = [v.key for v in levels.groups]
    # Omit classifier padding but retain both legal stop events.
    weight = net.lm_head.weight
    out = torch.cat((weight[: prompt.PAD + 1], weight[prompt.END : prompt.END + 1]))
    G, frame = moments.frame(out, keys, data["counts"])
    torch.cuda.synchronize()
    data["odds"] = G
    return data, dict(
        order=stats,
        resident=resident,
        tasks=Counter(r["task"] for r in turns),
        observed=book,
        frame=frame,
        trace=stamps,
        moments_s=end - start,
        metric_s=perf_counter() - end,
    )


def main(prefix, preflight, protocol, proof):
    start = s.begin("statistics", True)
    if protocol != s.PROTOCOL or proof != s.PROOF or s.PRIVATE.exists():
        raise ValueError("A unique registered collection is required")
    spec = old.read("prefix", prefix)
    pre = old.read("preflight", preflight)
    if (
        spec["preflight"] != preflight
        or not pre["passed"]
        or spec["initial"] != pre["initial"]
    ):
        raise ValueError("Different training inputs")
    bound = spec["bindings"] | s.bind(
        old.path("prefix"),
        old.path("preflight"),
        old.R / "bank.py",
        old.R / "learner.py",
        s.R / "moments.py",
        s.R / "collect.py",
    )
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        with device.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            arrays, report = collect(net, cache.turns, spec, pre)
            state = {k: v.cpu().contiguous() for k, v in arrays.items()}
    del arrays
    digest = learn.digest(state)
    file = c.install(s.PRIVATE, lambda f, data=state: f.write(save(data)))
    del state
    c.check(s.PRIVATE, file)
    assert learn.digest(load_file(s.PRIVATE)) == digest
    s.publish(
        "statistics",
        start,
        bound,
        **report,
        prefix=prefix,
        preflight=preflight,
        gpu=gpu,
        file=file,
        bytes=s.PRIVATE.stat().st_size,
        digest=digest,
        prefix_gpu=spec["gpu"],
        prefix_wall=spec["cost"]["wall_s"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
