"""One matched pass. The GPU loads one language model, frozen throughout."""

from __future__ import annotations
import gc
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from radial.stream_dialogue_writer import Dialogue, VARIANTS, CHANNELS
from research import train_stream_foreign as prior
from research import stream_dialogue_data as data
from research import stream_dialogue_features as view
from research.stream_dialogue_data import MEM, OUT, LOCAL, sha, write, read, frame, TASKS
from research.stream_foreign_features import gpu, resources, LIMIT

TRAINING = "35520bd7aa3690ed6e308d1dee502ee7e515151f06af17c12055943008c94512"
SEED = 842013
ADMISSION = OUT / "preflight.json"
BIND = [
    "radial/stream_" + k + ".py"
    for k in (
        "dialogue_writer",
        "visual_match",
        "match_router",
        "foreign",
        "foreign_decode",
        "foreign_words",
        "interleaved",
        "partner_field",
        "partner",
        "visual_slots",
    )
]
BIND += [
    "tests/test_stream_dialogue_writer.py",
    "research/train_stream_dialogue_writer.py",
    "research/stream_dialogue_features.py",
    "research/train_stream_foreign.py",
    "research/stream_foreign_features.py",
]


def bindings():
    return {k: sha(k) for k in BIND}


def files(arm):
    if arm not in VARIANTS:
        raise ValueError("Unknown writer")
    return OUT / (arm + ".json"), LOCAL / (arm + ".safetensors")


def format_for(variant):
    if variant not in VARIANTS:
        raise ValueError("Bad variant")
    return "handles" if variant == "handles" else "direct"


class Book(prior.Collection):
    def __init__(self):
        info = read(data.SOURCE)
        self.rows = np.load(MEM / "index.npy", allow_pickle=False)
        self.pictures = np.memmap(MEM / "objects", "<u4", "r")
        self.ids = {k: np.memmap(MEM / k, "<u4", "r") for k in data.ARMS}
        assert self.rows.dtype == data.INDEX and info["requests"] == len(self.rows)
        self.sizes, self.width, self.cost = data.sizing(self.rows)
        self.groups = data.serial(self.width)
        s = info["schedule"]
        assert (
            frame(np.concatenate(self.groups)) == s["order"]
            and frame(list(map(len, self.groups))) == s["boundaries"]
        )
        self.count = len(self.groups)
        self.part = "fit"

    def order(self):
        return self.groups

    def plan(self, cap):
        pieces = [v for group in self.groups for v in self.chunks(group, cap)]
        assert np.array_equal(np.concatenate(pieces), np.concatenate(self.groups))
        lengths = np.array(list(map(len, pieces)), dtype="i8")
        chosen = {}
        for j, k in enumerate(data.ARMS):
            padded = lengths * np.array([self.sizes[j, g].max() for g in pieces])
            assert int(padded.max()) <= cap
            chosen[k] = dict(
                positions=int(self.sizes[j].sum()),
                padded=int(padded.sum()),
                peak=int(padded.max()),
                supervised=int(self.rows[k + "_answer"].sum()),
            )
        return dict(
            pieces=len(pieces),
            partition=frame(lengths),
            arms=chosen,
            updates=self.count,
            tasks=np.bincount(self.rows["task"], minlength=len(TASKS)).tolist(),
            requests=len(self.rows),
            order=frame(np.concatenate(self.groups)),
        )


def make(language, mode):
    torch.manual_seed(SEED)
    model = Dialogue(language.config, mode).to("cuda")
    assert model.learned < 2500000 and all(p.dtype == torch.float32 for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0006, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    return model, optimizer


def begin(observation, small):
    gpu()
    net = prior.frozen()
    language = net.model.language_model
    if language.embed_tokens.weight is not net.lm_head.weight:
        raise ValueError("Untied model")
    num = sum(p.numel() for p in language.parameters())
    size = sum(p.numel() for p in net.parameters())
    del net
    bank, receipt = view.restore(observation, small=small)
    assert receipt["training"] == TRAINING and size - num == receipt["parameters"]["vision"]
    assert bank.size(1) == CHANNELS + (0 if small else language.config.hidden_size)
    base = dict(language=num, all_pretrained=size, torch=str(torch.__version__), **receipt["parameters"])
    return language, bank, base


def trial(language, bank, book, mode, cap):
    torch.cuda.reset_peak_memory_stats()
    arm = format_for(mode)
    model, opt = make(language, mode)
    initial = model.project[0].weight.detach().clone()
    frame_probe = model.compare.layers[-1].weight.detach().clone()
    group = book.order()
    longest = int(np.argmax([book.width[g].max() for g in group]))
    most = int(np.argmax([book.cost[g].sum() for g in group]))
    sample = np.linspace(0, len(group) - 1, 24, dtype=int).tolist()
    extra = int(np.argmax([(book.rows["task"][g] == TASKS.index("hand")).sum() for g in group]))
    stats = []
    for j, i in enumerate([longest, most, extra] + sample, 1):
        if j == 4:
            torch.cuda.synchronize()
            start = time.perf_counter()
        costs, norm = prior.step(
            model, opt, language, book, group[i], bank, arm, prior.learn_rate(j, len(group)), cap, j <= 3
        )
        stats.append(torch.stack((costs.mean(), norm)))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    assert torch.isfinite(torch.stack(stats)).all() and not torch.equal(initial, model.project[0].weight)
    assert not torch.equal(frame_probe, model.compare.layers[-1].weight)
    check = prior.diagnosis(language, model, book, bank, arm)
    assert torch.cuda.max_memory_allocated() <= LIMIT
    return dict(
        cap=cap,
        parameters=model.learned,
        mode=mode,
        steps=len(stats),
        timed=sample,
        stress=[longest, most, extra],
        checks=check,
        seconds=elapsed,
        projected=elapsed * len(group) / len(sample),
        memory=torch.cuda.max_memory_allocated(),
        max_norm=float(torch.stack(stats)[:, 1].max()),
    )


def preflight(pin):
    if ADMISSION.exists():
        raise FileExistsError(ADMISSION)
    start = time.perf_counter()
    pins = bindings()
    language, bank, base = begin(pin, False)
    book = Book()
    rejects = []
    for cap in prior.CAPS:
        measures = {}
        try:
            for mode in VARIANTS:
                subset = bank[:, -CHANNELS:].contiguous() if mode == "small" else bank
                measures[mode] = trial(language, subset, book, mode, cap)
                print(mode, measures[mode]["projected"], measures[mode]["memory"], flush=True)
                del subset
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            rejects.append(dict(variant=mode, cap=cap, used=torch.cuda.max_memory_allocated()))
        else:
            break
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("No safe allocation")
    assert max(z["projected"] for z in measures.values()) < 8 * 3600 and pins == bindings()
    write(
        ADMISSION,
        dict(
            training=TRAINING,
            observations=pin,
            bindings=pins,
            base=base,
            cap=cap,
            plan=book.plan(cap),
            rejected=rejects,
            probes=measures,
            seed=SEED,
            cost=resources(start),
        ),
    )
    print("ready", sha(ADMISSION), flush=True)


def validated(pin):
    if not pin or sha(ADMISSION) != pin:
        raise ValueError("Need the measured resource check")
    v = read(ADMISSION)
    if (
        v["bindings"] != bindings()
        or v["training"] != sha(data.SOURCE)
        or v["observations"] != sha(view.SOURCE)
        or v["seed"] != SEED
    ):
        raise ValueError("Method or sources changed")
    return v


def fit(mode, pin):
    info, path = files(mode)
    if info.exists() or path.exists():
        raise FileExistsError(info)
    start = time.perf_counter()
    arm = format_for(mode)
    initial = validated(pin)
    language, bank, base = begin(initial["observations"], mode == "small")
    assert initial["base"] == base
    book = Book()
    cap = initial["cap"]
    assert initial["plan"] == book.plan(cap)
    model, opt = make(language, mode)
    assert model.learned == initial["probes"][mode]["parameters"]
    logs = []
    metrics = []
    task_total = torch.zeros(len(TASKS), device=bank.device, dtype=torch.float64)
    n = examples = 0
    torch.cuda.synchronize()
    begin_fit = time.perf_counter()
    for i, g in enumerate(book.order(), 1):
        rate = prior.learn_rate(i, book.count)
        costs, norm = prior.step(
            model, opt, language, book, g, bank, arm, rate, cap, diagnose=i in (1, book.count)
        )
        kind = torch.tensor(book.rows["task"][g].tolist(), dtype=torch.long, device=bank.device)
        task_total.scatter_add_(0, kind, costs.double())
        metrics.append(torch.stack((costs.mean(), norm)))
        examples += len(g)
        n += len(g)
        if i % 32 == 0 or i == book.count:
            values = torch.stack(metrics).cpu().numpy()
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite training")
            log = dict(
                step=i,
                elapsed=time.perf_counter() - begin_fit,
                requests=n,
                lr=rate,
                loss=float(values[:, 0].mean()),
                max_norm=float(values[:, 1].max()),
                peak=torch.cuda.max_memory_allocated(),
            )
            logs.append(log)
            print(i, examples, round(log["elapsed"], 2), round(log["loss"], 6), log["peak"], flush=True)
            metrics = []
            n = 0
    torch.cuda.synchronize()
    seconds = time.perf_counter() - begin_fit
    assert examples == len(book.rows) and not any(
        p.requires_grad or p.grad is not None for p in language.parameters()
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.eval()
    state = model.state_dict()
    save_file(state, str(path), metadata=dict(admission=pin, variant=mode))
    replay = Dialogue(language.config, mode)
    replay.load_state_dict(load_file(str(path)), strict=True)
    assert all(torch.equal(state[k].cpu(), v) for k, v in replay.state_dict().items())
    check = prior.diagnosis(language, replay.cuda().eval(), book, bank, arm)
    assert initial == validated(pin)
    used = resources(start)
    assert used["allocated"] <= LIMIT and used["swap"] == 0
    params = (
        base["language"]
        + base["atlas"]
        + base["stem"]
        + model.learned
        + (0 if mode == "small" else base["vision"])
    )
    report = dict(
        mode=mode,
        preflight=pin,
        plan=initial["plan"],
        observations=initial["observations"],
        training=TRAINING,
        bindings=bindings(),
        encoder=base,
        adapter=model.learned,
        total=params,
        weights=sha(path),
        bytes=path.stat().st_size,
        online_nats={
            k: float(v / n)
            for k, v, n in zip(TASKS, task_total.tolist(), initial["plan"]["tasks"], strict=True)
        },
        steps=book.count,
        trace=logs,
        cost=used,
        optimization=seconds,
        checks=check,
    )
    write(info, report)
    print("complete", mode, sha(info), sha(path), used, flush=True)


def restore(mode, pin, language, device="cuda"):
    info, path = files(mode)
    if not pin or sha(info) != pin:
        raise ValueError("Terminal weights required")
    r = read(info)
    settings = validated(r["preflight"])
    if (
        r["mode"] != mode
        or r["weights"] != sha(path)
        or r["plan"] != settings["plan"]
        or r["bindings"] != bindings()
    ):
        raise ValueError("Incomplete dialogue fit")
    model = Dialogue(language.config, mode)
    model.load_state_dict(load_file(str(path)), strict=True)
    assert model.learned == r["adapter"]
    return model.to(device).eval().requires_grad_(False), r


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "preflight":
        preflight(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "fit":
        fit(*sys.argv[2:])
    else:
        raise SystemExit("train_stream_dialogue_writer preflight PIN or fit VARIANT PIN")
