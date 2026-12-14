"""Compare equal-presentation rehearsal, new questions, and paired reading at fixed capacity."""

from __future__ import annotations

import os
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from radial.stream_glance_reader import Reader
from radial.stream_glance import Selector
from radial.stream_image_pointer import marginal
from research import (
    enroll_stream_parallel as data,
    prepare_stream_parallel as plan,
    train_stream_glance as earlier,
    stream_glance_lesson as lesson,
)
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

PUBLIC = data.PUBLIC
PRIVATE = data.PRIVATE
ARMS = ("replay", "more", "together")
REG = PUBLIC / "jobs.json"
CODES = (
    "research/train_stream_parallel.py",
    "research/stream_glance_lesson.py",
    "research/train_stream_glance.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
    "radial/stream_image_pointer.py",
    "radial/stream_glance.py",
    "radial/stream_glance_reader.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
)
RATE = 0.0003
MAX_STEPS = 17000


def setup(net, device):
    net.to(device).train().requires_grad_(True)
    groups = [
        dict(
            params=[p for p in net.parameters() if (p.ndim >= 2) == decay],
            peak=RATE,
            weight_decay=0.1 if decay else 0.0,
        )
        for decay in (False, True)
    ]
    torch.manual_seed(plan.SEED)
    return torch.optim.AdamW(
        groups, lr=RATE, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda"
    )


def squared(scores):
    """1 - affinity, exact support masks shared. Use log probabilities before exp.

    Taking sqrt(softmax) first gives 0/0 in the derivative on padded cells.
    Exponentiating the half-summed log probabilities suppresses these terms.
    """
    if scores.ndim != 2 or len(scores) % 2 or not len(scores):
        raise ValueError("Interleave a first and second printing of each question")
    x, y = scores[0::2], scores[1::2]
    torch._assert_async(((x > -torch.inf) == (y > -torch.inf)).all(), "Offset support changed")
    a = F.log_softmax(x, dim=-1)
    b = F.log_softmax(y, dim=-1)
    return 1 - ((a + b) * 0.5).exp().sum(-1)


def objective(scores, labels, pairs, align):
    nll = marginal(scores, labels)
    top = scores.argmax(-1, keepdim=True)
    n = len(scores)
    loss = nll.mean()
    if pairs:
        torch._assert_async((labels[0::2] == labels[1::2]).all(), "Unpaired answer locations")
        penalty = squared(scores)
        if align:
            loss = loss + 2 * penalty.mean()
    with torch.no_grad():
        hits = (top == labels).any(-1)
        zero = loss.new_zeros(())
        values = [
            loss,
            loss.new_tensor(n),
            hits.sum(),
            nll.sum(),
            penalty.sum() if pairs else zero,
            loss.new_tensor(n // 2 if pairs else 0),
            (top[0::2] == top[1::2]).sum() if pairs else zero,
            (hits[0::2] & hits[1::2]).sum() if pairs else zero,
        ]
        return loss, torch.stack(values).double()


class Aligned(data.material.Cache):
    """Same question and page marks as English, own palette. The raw order has two adjacent views."""

    def __init__(self, device):
        root = plan.STORE
        self.roster = np.fromfile(root / "roster", plan.INDEX)
        self.labels = np.fromfile(root / "positions", "<u4")
        self.bank = torch.from_numpy(np.load(root / "bank.npy", allow_pickle=False)).to(device)
        self.device = device
        x = np.fromfile(root / "index", "<u2")
        y = np.fromfile(root / "layout", "u1").reshape(-1, plan.SIDE)
        assert len(x) == len(y) and x.min() > 0 and x.max() < len(self.bank)
        self.keys = torch.from_numpy(x.astype("i4")).to(device)
        self.layout = torch.from_numpy(y).to(device)
        self.arange = torch.arange(960, device=device)[None]


def prepare(info, device):
    english = data.material.Cache(data.SOURCE, device)
    english.bank = english.bank[:, 128:].contiguous()
    chinese = Aligned(device)
    order, check = plan.order(english.roster, chinese.roster)
    assert check == info["curriculum"] and len(order) == check["total"]["steps"] <= MAX_STEPS
    return order, english, chinese


def interleave(ids):
    return np.stack((2 * ids, 2 * ids + 1), axis=1).reshape(-1)


def update(arm, model, opt, sources, i, cuda=True):
    order, english, chinese = sources
    group, n, repeated, new = order[i - 1]
    pairs = group != "en"
    table = chinese if pairs else english
    raw = repeated if arm == "replay" else new
    batch = interleave(raw) if pairs else raw
    page, labels = table.get(n, batch)

    def forward(part):
        assert part == 0
        return objective(model(page, table.bank), labels, pairs, arm == "together")

    return lesson.update(model, opt, "find", i, len(order), forward, cuda=cuda)


def measured(acc, steps):
    loss, n, exact, nll, hell, pairs, same, both, norm = acc.tolist()
    return dict(
        mean_loss=loss / steps,
        questions=int(n),
        exact=exact / n,
        nll=nll / n,
        pairs=int(pairs),
        mean_hellinger_squared=hell / pairs if pairs else None,
        agreement=same / pairs if pairs else None,
        both=both / pairs if pairs else None,
        mean_gradient=norm / steps,
    )


def check():
    """Autograd vs an analytic calculation on legal glyph spans, ignoring padding."""
    z = torch.tensor(
        [[1.0, 2.0, -torch.inf, 1.5], [0.0, 1.0, -torch.inf, -2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    t = torch.tensor([[0, 3, -1], [0, 3, -1]])
    value, _ = objective(z, t, True, True)
    value.backward()
    p = z.detach().softmax(-1)
    gold = p.clone()
    gold[:, [1, 2]] = 0
    h = (p[0] * p[1]).sqrt()
    expected = (p - gold / gold.sum(1, keepdim=True)) / 2 + (h.sum() * p - h)
    error = float((z.grad - expected).abs().max())
    assert error < 1e-13 and not z.grad[:, 2].any()
    return dict(loss=float(value.detach()), max_abs_error=error, masked=float(z.grad[:, 2].abs().max()))


def manifest(compiled):
    data.closed(plan.MATERIAL)
    report = plan.verify(compiled)
    total = report["curriculum"]["total"]
    assert (
        32 < total["steps"] <= MAX_STEPS
        and total["cmrc"] == 2 * 9608 * 4
        and total["new"] == 2 * 20538 * 4
    )
    return dict(
        method=data.METHOD,
        source=plan.MATERIAL,
        compiled=compiled,
        code={k: sha(k) for k in CODES},
        earlier=sha(earlier.REG),
        parameters=381666,
        arms=list(ARMS),
        total=total,
        rate=RATE,
        seed=plan.SEED,
        multiplier=2,
        diagnostic=check(),
    )


def register(pin):
    if REG.exists():
        raise ValueError("Keep registration")
    cg = data.cpu()
    record = manifest(pin)
    assert int((cg / "memory.swap.max").read_text()) == 0
    write(REG, record)
    print("registration", sha(REG), record["total"], record["diagnostic"])


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown continuation")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def guard(start):
    cost = earlier.guard(start)
    if cost["wall_seconds"] >= 6000:
        raise RuntimeError("Time cap")
    return cost


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta == manifest(meta["compiled"])
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        net = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(net)
        assert initial == evidence["final"]
        assert net.dimensions()["total"] == meta["parameters"]
        opt = setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = prepare(read(plan.REPORT), owner.device)
        if root.exists():
            state = earlier.resume(root, net, opt, tags)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        before = i = state["step"]
        session = dict(start=i, invocation=os.environ["INVOCATION_ID"], energy=entry)
        state["runs"].append(session)
        torch.cuda.synchronize()
        begin = since = perf_counter()
        acc = None
        for i in range(before + 1, tags["total"] + 1):
            val = update(arm, net, opt, sources, i)
            acc = val if acc is None else acc + val
            if i % 128 and i != tags["total"]:
                continue
            summary = measured(acc, i - before)
            moment = perf_counter()
            now = guard(start)
            session.update(step=i, seconds=moment - begin, resources=now)
            row = dict(begin=before, step=i, seconds=moment - since, **summary)
            state["history"].append(row)
            state["step"] = i
            print(
                arm,
                i,
                round(summary["nll"], 5),
                round(summary["exact"], 5),
                round(moment - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=tags))
            acc = None
            since = moment
            before = i
        terminal = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == terminal["step"] == tags["total"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(x["questions"] for x in history) == meta["total"]["presentations"]
        assert 2 * sum(x["pairs"] for x in history) == meta["total"]["new"] + meta["total"]["cmrc"]
        final = earlier.signature(net)
        assert final == terminal["tensors"] != initial
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(net), str(file))
        restored = Selector("shift")
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            final=final,
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            recovery=sha(root / "cursor.json"),
            checkpoint=terminal["checkpoint"],
            history=history,
            progress=sha(root / "history.json"),
            runs=state["runs"],
            train_seconds=sum(h["seconds"] for h in history),
            last_energy=energy(owner.gpus),
            cost=guard(start),
        )
        write(target, record)
        print("fit", arm, sha(target), record["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
