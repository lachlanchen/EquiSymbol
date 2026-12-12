"""Paired causal fine tuning. No vocabulary additions to the parent weights."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from safetensors.torch import save_file, load_file

from radial.stream_atlas import Reader, features
from radial.stream_codec import V, PAD
from radial.stream_interleaved import Adapter, Occurrences
from research.check_stream_mixed_material import DEST as RECOUNT, PIN
from research.stream_exam_kit import restore
from research.stream_mixed_material import TASKS, DIRECTORY, verified, RELEASE
from research.stream_kana_material import LOCAL, PUBLIC
from research.stream_legend import read, write, sha
from research.train_stream_atlas import RESULT as ATLAS, TARGET as OPTICS
from research.select_stream_assistant import RESULT as SELECTION

ARMS = ("visual", "handles")
BATCH = 64
BLOCK = 8192
SEED = 744105
UPDATES = 6144
MAXPOS = 8192
LIMIT = 19 * 2**30
RECOUNT_PIN = "0dc9249cbda39488a7fd0eb4da61f1b7838a2eb69e8c07a840da5c1e3a8c7bd0"
FIRST = PUBLIC / "admission.json"
ADMISSION = PUBLIC / "admission-v2.json"
BOUND = tuple(
    map(
        Path,
        [
            "radial/stream_language.py",
            "radial/stream_mix_decode.py",
            "radial/stream_interleaved.py",
            "research/stream_exam_kit.py",
            "radial/ink_model.py",
            "research/train_stream_interleaved.py",
            "tests/test_stream_interleaved.py",
            "tests/test_train_stream_interleaved.py",
            "research/check_stream_mixed_material.py",
            "evidence/stream-v1/interleaved/engine.md",
        ],
    )
)


def receipt(arm):
    if arm not in ARMS:
        raise ValueError("Unknown fit")
    return PUBLIC / (arm + ".json")


def bindings():
    if sha(RECOUNT) != RECOUNT_PIN or sha(RELEASE) != PIN:
        raise ValueError("Mismatched training data")
    return {str(k): sha(k) for k in (*BOUND, RELEASE, RECOUNT)}


def rate(i):
    if not 1 <= i <= UPDATES:
        raise ValueError("Update number outside schedule")
    scale = i / 256 if i <= 256 else 0.1 + 0.45 * (1 + math.cos(math.pi * (i - 256) / (UPDATES - 256)))
    return 0.0006 * scale


def load_reader(pin, device):
    if sha(ATLAS) != pin:
        raise ValueError("Optical admission changed")
    return Reader.load(OPTICS / "model.json", expected=read(ATLAS)["manifest"], device=device)


def optics(pin, device):
    r = load_reader(pin, device)
    ink = np.load(DIRECTORY / "ink.npy", allow_pickle=False)
    # Fresh storage outside inference_mode can participate in backpropagation.
    h = features(r.model, torch.from_numpy(ink), r.views, 256).clone()
    info = dict(
        manifest=read(ATLAS)["manifest"],
        style=r.model.style,
        views=r.views,
        parameters=sum(t.numel() for t in r.model.parameters()),
        size=list(h.shape),
        sha256=hashlib.sha256(h.cpu().numpy()).hexdigest(),
    )
    return h, info


@dataclass
class Batch:
    ids: torch.Tensor
    occ: Occurrences | None
    owner: torch.Tensor
    slot: torch.Tensor
    target: torch.Tensor
    size: torch.Tensor
    group: torch.Tensor

    def measure(self, net, keys, a):
        rows = a.states(net, keys, self.ids, self.occ)
        score = a.score(keys, rows[self.owner, self.slot], a.keys(rows, self.occ), self.owner)
        cost = score.loss(self.target)
        # An image and an arbitrary-length handle each contribute through the
        # mean of their own native reply, followed by an equal question mean.
        per = cost.new_zeros(len(self.ids)).scatter_add(0, self.owner, cost)
        return per / self.size

    def parts(self, per):
        return per.new_zeros(4).scatter_add_(0, self.group, per.detach())


class Cases:
    def __init__(self, part):
        self.idx = np.load(DIRECTORY / (part + ".npy"), allow_pickle=False)
        self.bank = np.memmap(DIRECTORY / (part + ".u32"), mode="r", dtype="<u4")
        self.ids = {
            k: np.memmap(DIRECTORY / (part + "." + k + ".u16"), mode="r", dtype="<u2")
            for k in ("h", "v")
        }
        self.lengths = np.maximum(
            *[self.idx[k + "prompt"] + self.idx[k + "reply"] - 1 for k in self.ids]
        )
        self.counts = np.bincount(self.idx["task"].astype(int))
        if (
            len(self.counts) != len(TASKS)
            or not self.counts.min()
            or not len(self.idx)
            or len(self.idx) % BATCH
            or self.lengths.max() > 1024
        ):
            raise ValueError("Invalid training index")

    def groups(self, epoch):
        if epoch == 0:
            return self.lengths.argsort(kind="stable").reshape(-1, BATCH)
        rng = np.random.default_rng(SEED + epoch)
        p = rng.permutation(len(self.idx)).reshape(-1, BLOCK)
        order = np.take_along_axis(
            p, np.argsort(self.lengths[p], axis=1, kind="stable"), axis=1
        ).reshape(-1, BATCH)
        return order[rng.permutation(len(order))]

    def chunks(self, group):
        n = (int(self.lengths[group].max()) + 7) // 8 * 8
        yield from np.array_split(group, math.ceil(len(group) * n / MAXPOS))

    def batch(self, group, drawings, device):
        k = "h" if drawings is None else "v"
        rows = self.idx[group]
        prompt = rows[k + "prompt"].astype(np.int64)
        size = rows[k + "reply"].astype(np.int64)
        length = prompt + size - 1
        t = np.arange((int(length.max()) + 7) // 8 * 8)[None, :]
        base = rows[k + "start"][:, None].astype(np.int64)
        # Don't even use subsequent rows as inactive padding.
        ids = self.ids[k][base + np.minimum(t, length[:, None] - 1)].astype(np.int64)
        ids[t >= length[:, None]] = PAD
        owner, slot = np.nonzero((t >= prompt[:, None] - 1) & (t < length[:, None]))
        target = self.ids[k][base[owner, 0] + slot + 1].astype(np.int64)

        def array(x):
            return torch.from_numpy(x).to(device, non_blocking=True)

        occ = None
        if k == "v":
            count = int(rows["unique"].max())
            total = int(rows["positions"].max())
            ind = rows["object"][:, None] + np.minimum(
                np.arange(count)[None, :], rows["unique"][:, None] - 1
            )
            addresses = self.bank[ind].astype(np.int64)
            # The answer may also contain images. It is never an addressable source.
            i, j = np.nonzero((ids >= V) & (t < prompt[:, None]))
            order = np.arange(len(i)) - (rows["positions"].cumsum(dtype=np.int64) - rows["positions"])[i]
            pos = np.zeros((len(rows), total), np.int64)
            obj = np.zeros_like(pos)
            pos[i, order] = j
            obj[i, order] = ids[i, j] - V
            p = array(pos)
            occ = Occurrences(p, p > 0, array(obj), drawings[array(addresses)])
        return Batch(
            array(ids),
            occ,
            array(owner),
            array(slot),
            array(target),
            array(size),
            array(rows["task"].astype(np.int64)),
        )


def hashed(groups):
    return hashlib.sha256(groups.astype("<u4").tobytes()).hexdigest()


def schedule(data):
    out = []
    for epoch in (1, 2):
        order = data.groups(epoch)
        if (
            not np.array_equal(np.sort(order.ravel()), np.arange(len(data.idx)))
            or len(order) * 2 != UPDATES
        ):
            raise ValueError("Incomplete or duplicated epoch")
        sizes = np.maximum.reduceat(data.lengths[order].ravel(), np.arange(0, order.size, BATCH))
        out.append(
            dict(
                epoch=epoch,
                sha=hashed(order),
                groups=len(order),
                rows=order.size,
                max_padded_positions=int(((sizes.astype(np.int64) + 7) // 8 * 8).sum()) * BATCH,
            )
        )
    return out


def overlap():
    def chart_names(part):
        with (DIRECTORY / (part + ".jsonl")).open() as fp:
            return [json.loads(line)[1] for line in fp if line.startswith('["chart-')]

    fit = set(chart_names("fit"))
    dev = chart_names("dev")
    shared = len(fit & set(dev))
    shared_rows = sum(char in fit for char in dev)
    if (shared, shared_rows) != (533, 745) or len(set(dev)) != 545:
        raise ValueError("Unexpected historical character overlap")
    return dict(
        train_labels=len(fit),
        development_labels=len(set(dev)),
        shared=shared,
        shared_rows=shared_rows,
        unit="normalized outline",
        earlier_check=sha(FIRST),
    )


def preflight():
    from radial.stream_language import StreamLM, LanguageConfig

    if ADMISSION.exists() or torch.cuda.is_available() or torch.get_num_threads() != 1:
        raise ValueError("Use original single-CPU admission")
    start = time.monotonic()
    verified(PIN)
    pins = bindings()
    train = Cases("fit")
    dev = Cases("dev")
    order = schedule(train)
    cfg = LanguageConfig(width=64, heads=4, kv=2, depth=3, hidden=128)
    actual = LanguageConfig(width=640, heads=10, kv=5, depth=16, hidden=1728)
    torch.manual_seed(SEED)
    g = StreamLM(cfg).requires_grad_(False).eval()
    table = g.dic()
    drawings = torch.randn(len(np.load(DIRECTORY / "ink.npy", mmap_mode="r")), 8)
    checks = {}
    for arm in ARMS:
        visual = arm == "visual"
        t = Adapter(cfg, 8 if visual else 0)
        selected = np.asarray([int(np.flatnonzero(train.idx["task"] == i)[0]) for i in range(4)])
        b = train.batch(selected, drawings if visual else None, "cpu")
        losses = b.measure(g, table, t)
        losses.sum().backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in t.parameters()):
            raise ValueError("Gradient failure")
        if not torch.isfinite(losses).all() or any(p.grad is not None for p in g.parameters()):
            raise ValueError("Unexpected loss or unfrozen parameter")
        upper = Adapter(actual, 1024 if visual else 0).learned
        assert upper <= 1_500_000
        checks[arm] = dict(
            random_costs=losses.detach().tolist(),
            parameters_max=upper,
            count=sum(p.numel() for p in t.parameters()),
        )
        for data in (train, dev):
            cases = np.array([int(data.lengths.argmax()), int(data.lengths.argmin())])
            z = data.batch(cases, drawings if visual else None, "cpu")
            for j, index in enumerate(cases):
                record = data.idx[index]
                k = "v" if visual else "h"
                position = int(record[k + "start"])
                n = int(record[k + "prompt"])
                length = int(record[k + "reply"])
                expected = data.ids[k][position : position + n + length].tolist()
                assert z.ids[j, : len(expected) - 1].tolist() == expected[:-1]
                assert z.target[z.owner == j].tolist() == expected[n:]
                if visual:
                    assert int(z.occ.index[j].max()) < n
    assert pins == bindings()
    write(
        ADMISSION,
        dict(
            historical_character_exposure=overlap(),
            bindings=pins,
            indices=order,
            development=hashed(dev.groups(0)),
            cpu=checks,
            seconds=time.monotonic() - start,
            invocation=os.environ.get("INVOCATION_ID"),
        ),
    )
    print(ADMISSION, sha(ADMISSION), checks)


def gpu():
    if (
        torch.cuda.device_count() != 1
        or "4090" not in torch.cuda.get_device_name()
        or torch.cuda.mem_get_info()[0] < LIMIT
    ):
        raise RuntimeError("Require one available RTX 4090-class card")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(LIMIT / torch.cuda.get_device_properties(0).total_memory)


def epoch(data, net, table, a, bank, i, opt, notes, start, step):
    t = time.monotonic()
    a.train(opt is not None)
    loss = torch.zeros(4, dtype=torch.float64, device=table.device)
    prev = 0
    padded = supervised = micros = 0
    groups = data.groups(i)
    norms = []
    take = time.monotonic()
    for j, group in enumerate(groups):
        if opt:
            step += 1
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = rate(step)
        for rows in data.chunks(group):
            ex = data.batch(rows, bank, table.device)
            padded += ex.ids.numel()
            micros += 1
            supervised += ex.target.numel()
            with torch.set_grad_enabled(bool(opt)), torch.autocast(
                table.device.type, dtype=torch.bfloat16, enabled=bool(opt)
            ):
                per = ex.measure(net, table, a)
                total = per.sum() / len(group)
            if opt:
                total.backward()
            loss += ex.parts(per)
        if opt:
            norm = torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
            norms.append(norm.detach())
            opt.step()
            if (j + 1) % 128 == 0 or j + 1 == len(groups):
                amount = float(loss.sum())
                spent = time.monotonic() - start
                peak = torch.cuda.max_memory_allocated()
                if peak > LIMIT or not math.isfinite(amount):
                    raise ArithmeticError("Over GPU budget or invalid training")
                now = time.monotonic()
                log = dict(
                    step=step,
                    epoch=i,
                    rate=rate(step),
                    loss=(amount - prev) / (len(norms) * BATCH),
                    seconds=spent,
                    peak=peak,
                    padded=padded,
                    time_last=now - take,
                    norm_max=float(torch.stack(norms).max()),
                )
                notes.append(log)
                print(
                    i,
                    step,
                    round(log["loss"], 5),
                    round(log["norm_max"], 4),
                    round(spent, 2),
                    round(peak / 2**30, 2),
                    flush=True,
                )
                take = now
                norms = []
                prev = amount
    torch.cuda.synchronize()
    mean = loss.cpu().numpy() / data.counts
    if not np.isfinite(mean).all():
        raise ArithmeticError("Nonfinite task loss")
    tag = "v" if bank is not None else "h"
    if supervised != int(data.idx[tag + "reply"].sum()):
        raise ValueError("Reply positions changed")
    clock = time.monotonic() - t
    inputs = int((data.idx[tag + "prompt"] + data.idx[tag + "reply"] - 1).sum())
    return step, dict(
        sha256=hashed(groups),
        requests=len(data.idx),
        microbatches=micros,
        padded=padded,
        inputs=inputs,
        supervised=supervised,
        seconds=clock,
        padded_s=padded / clock,
        inputs_s=inputs / clock,
        by_task=dict(zip(TASKS, mean.tolist())),
        macro=float(np.mean(mean)),
    )


def fit(arm, admission, decision, atlas):
    target = receipt(arm)
    location = LOCAL / arm
    if target.exists() or location.exists():
        raise FileExistsError("Preserve original fit")
    if sha(ADMISSION) != admission or read(ADMISSION)["bindings"] != bindings():
        raise ValueError("Unverified preparation")
    if sha(SELECTION) != decision or sha(ATLAS) != atlas:
        raise ValueError("Unexpected parent")
    t = time.monotonic()
    verified(PIN)
    train = Cases("fit")
    dev = Cases("dev")
    checks = read(ADMISSION)
    if schedule(train) != checks["indices"] or hashed(dev.groups(0)) != checks["development"]:
        raise ValueError("Schedule changed")
    gpu()
    parent = restore("chosen", decision, "cuda")
    net = parent.net
    table = net.dic().detach()
    if net.training or table.dtype != torch.float32:
        raise ValueError("Expected original frozen language checkpoint")
    desc = None
    bank = None
    if arm == "visual":
        bank, desc = optics(atlas, "cuda")
    torch.cuda.synchronize()
    torch.manual_seed(SEED)
    a = Adapter(net.cfg, bank.size(-1) if bank is not None else 0).to("cuda")
    if a.learned > 1_500_000:
        raise ValueError("Over parameter allowance")
    opt = torch.optim.AdamW(a.parameters(), lr=rate(1), betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    step = 0
    start = time.monotonic()
    epochs = []
    notes = []
    location.mkdir(parents=True, exist_ok=False)
    for i in (1, 2):
        step, row = epoch(train, net, table, a, bank, i, opt, notes, start, step)
        _, val = epoch(dev, net, table, a, bank, 0, None, None, start, step)
        if row["sha256"] != checks["indices"][i - 1]["sha"] or val["sha256"] != checks["development"]:
            raise ValueError("Unexpected order")
        name = location / (f"epoch-{i}.safetensors")
        save_file({k: v.detach().contiguous().cpu() for k, v in a.state_dict().items()}, str(name))
        epochs.append(
            dict(
                epoch=i,
                update=step,
                train=row,
                development=val,
                file=str(name),
                weights=sha(name),
                size=name.stat().st_size,
            )
        )
        print("development", i, val["macro"], val["by_task"], epochs[-1]["weights"], flush=True)
    assert all(p.grad is None for p in net.parameters()) and step == UPDATES
    chosen = min(epochs, key=lambda e: (e["development"]["macro"], -e["epoch"]))
    a.load_state_dict(load_file(chosen["file"]), strict=True)
    # Preserve measured validation for both epochs. Check the reloaded selected state.
    _, again = epoch(dev, net, table, a, bank, 0, None, None, start, step)
    if abs(again["macro"] - chosen["development"]["macro"]) > 1e-6:
        raise ValueError("Restored development loss changed")
    if checks["bindings"] != bindings() or sha(SELECTION) != decision or sha(ATLAS) != atlas:
        raise ValueError("Source changed during fit")
    record = dict(
        arm=arm,
        admission=admission,
        language=decision,
        base=parent.census(),
        base_head_active=False,
        trainable=a.learned,
        drawing_dim=a.drawing_dim,
        stroke=atlas,
        descriptors=desc,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seed=SEED,
        steps=step,
        selected=chosen["epoch"],
        weights=chosen["weights"],
        file=chosen["file"],
        epochs=epochs,
        reloaded=again,
        measurements=notes,
        peak=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        setup=start - t,
        total=time.monotonic() - t,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        invocation=os.environ.get("INVOCATION_ID"),
    )
    if record["peak"] > LIMIT or record["total"] > 6000:
        raise ValueError("Training outside declared resource budget")
    write(target, record)
    print(target, sha(target), record["selected"], record["weights"])


def load_fit(arm, pin, decision, atlas, cfg, device):
    if sha(receipt(arm)) != pin:
        raise ValueError("Wrong adaptation hash")
    h = read(receipt(arm))
    if (
        h["arm"] != arm
        or sha(SELECTION) != decision
        or sha(ATLAS) != atlas
        or h["language"] != decision
        or h["stroke"] != atlas
        or sha(ADMISSION) != h["admission"]
        or read(ADMISSION)["bindings"] != bindings()
        or h["base"]["weights"] != read(SELECTION)["weights"]
        or sha(h["file"]) != h["weights"]
    ):
        raise ValueError("Unverified adapter or base")
    a = Adapter(cfg, h["drawing_dim"])
    if a.learned != h["trainable"]:
        raise ValueError("Changed trainable inventory")
    a.load_state_dict(load_file(h["file"]), strict=True)
    return a.eval().requires_grad_(False).to(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=(*ARMS, "check"))
    p.add_argument("pins", nargs="*")
    args = p.parse_args()
    if args.arm == "check":
        preflight()
    else:
        from research.stream_runtime import job

        with job(0.78) as owner:
            if owner.world != 1:
                raise RuntimeError("Single card fit only")
            fit(args.arm, *args.pins)
