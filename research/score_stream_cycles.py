"""Score literal alternatives and their natural stop under both full vocabularies."""

from __future__ import annotations
from time import perf_counter
import gc
import math
import os
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from research.stream_choice_cycles import ARMS, COUNTS, PUB, HOME, verify, views, label_words
from research.stream_exam_kit import sha, write, save_rows, load_rows, restore
from research.stream_exam_runtime import Evaluation, bounded
from research.stream_runtime import job

SEAL = PUB / "freeze.json"
CODE = [
    "research/score_stream_cycles.py",
    "research/stream_choice_cycles.py",
    "research/stream_exam_runtime.py",
    "research/stream_exam_kit.py",
    "research/stream_runtime.py",
]


def binding(pin):
    prep = verify(pin)
    return dict(
        preparation=pin, sources={k: sha(k) for k in CODE}, selection=prep["registration"]["decision"]
    )


def location(arm, task):
    assert arm in ARMS and task in COUNTS
    return HOME / "scores" / f"{arm}-{task}.jsonl.gz"


def check(table, obs):
    assert len(table) == len(obs)
    for q, y in zip(table, obs, strict=True):
        assert (q["i"], q["order"], q["content"]) == (y["i"], y["order"], y["content"])
        assert len(y["scores"]) == q["options"]
        assert all(len(v) == 2 and all(math.isfinite(k) and k >= 0 for k in v) for v in y["scores"])
        assert math.fsum(math.exp(-w - e) for w, e in y["scores"]) <= 1.00001


@torch.inference_mode()
def vector(engine, batch):
    # One pass per possible word. Right padding is strictly after the scores.
    teacher = engine.external
    packed = [p + word for p, word, end in batch]
    widths = list(map(len, packed))
    width = max(widths)
    assert width <= 1024
    device = engine.device
    src = torch.tensor([s + [0] * (width - len(s)) for s in packed], device=device, dtype=torch.long)
    start = torch.tensor([len(p) - 1 for p, w, e in batch], device=device)
    stops = torch.tensor(widths, device=device)
    j = torch.arange(width, device=device)
    use = (j[None] >= start[:, None]) & (j[None] < stops[:, None])
    if teacher:
        state = engine.net.model(src, use_cache=False)[0]
        logits = engine.net.lm_head(state[use])
    else:
        dictionary = engine.net.dic()
        state = engine.net.states(src, keys=dictionary)
        logits = F.linear(state[use], dictionary)
    truth = torch.tensor([idx for _, w, e in batch for idx in w + [e]], dtype=torch.long, device=device)
    cost = F.cross_entropy(logits.float(), truth, reduction="none")
    groups = cost.cpu().split([len(w) + 1 for _, w, e in batch])
    return [(math.fsum(t[:-1].tolist()), t[-1].item()) for t in groups]


def run(system, task, prep):
    start = perf_counter()
    arm = system.name
    engine = Evaluation(system)
    data = views(prep, arm, task)
    labels = label_words(arm, system.codec)
    assert labels == prep["systems"][arm]["labels"]
    end = labels["stop"]
    requests = [
        (i, v["prompt"], word, end)
        for i, v in enumerate(data)
        for word in labels["words"][: v["options"]]
    ]
    lengths = [len(a) + len(b) for i, a, b, e in requests]
    estimates = [None] * len(requests)
    calls = padded = 0
    for ids in bounded(lengths, positions=16384, max_batch=96):
        predicted = vector(engine, [requests[k][1:] for k in ids])
        for j, o in zip(ids, predicted, strict=True):
            estimates[j] = o
        calls += 1
        padded += len(ids) * max(lengths[k] for k in ids)
    measured = perf_counter() - start
    assert sum(lengths) == prep["systems"][arm]["data"][task]["counts"]["full_tokens"]
    out = [dict(i=r["i"], order=r["order"], content=r["content"], scores=[]) for r in data]
    drift = 0.0
    probes = 0
    for value, (j, p, w, e) in zip(estimates, requests, strict=True):
        out[j]["scores"].append(value)
        if data[j]["i"] == 0:
            x = engine.single_cost(p, w)
            y = engine.single_cost(p, w + [e])
            drift = max(drift, abs(x - value[0]), abs(y - sum(value)))
            probes += 2
    assert drift < 0.005
    check(data, out)
    path = location(arm, task)
    sealed = save_rows(path, out)
    check(data, list(load_rows(path, sealed)))
    invoice = dict(
        file=sealed,
        views=len(data),
        attempts=len(requests),
        input_steps=sum(lengths),
        padded=padded,
        batches=calls,
        single_probes=probes,
        max_drift=drift,
        scoring_seconds=measured,
        full_seconds=perf_counter() - start,
    )
    print(arm, task, invoice, flush=True)
    return invoice


def main(pin):
    t = perf_counter()
    assert not SEAL.exists()
    spec = binding(pin)
    prep = verify(pin)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    n, d = map(int, (cg / "cpu.max").read_text().split())
    assert (
        n <= 2 * d
        and int((cg / "memory.max").read_text()) <= 16 * 2**30
        and not int((cg / "memory.swap.max").read_text())
    )
    with job(0.72) as gpu, torch.inference_mode():
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        arms = {}
        for arm in ARMS:
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            system = restore(arm, spec["selection"], gpu.device)
            assert system.head is None and next(system.net.parameters()).dtype == torch.float32
            cost = {task: run(system, task, prep) for task in COUNTS}
            arms[arm] = dict(
                system=system.census(), tasks=cost, device=gpu.usage(), seconds=perf_counter() - start
            )
            assert torch.cuda.max_memory_allocated() <= 18 * 2**30
            del system
            gc.collect()
            torch.cuda.empty_cache()
        assert binding(pin) == spec
        write(
            SEAL,
            dict(
                settings=spec,
                arms=arms,
                seconds=perf_counter() - t,
                memory=int((cg / "memory.peak").read_text()),
                swap=int((cg / "memory.swap.peak").read_text()),
                invocation=os.environ["INVOCATION_ID"],
                precision="FP32",
            ),
        )
        print(sha(SEAL))


if __name__ == "__main__":
    main(sys.argv[1])
