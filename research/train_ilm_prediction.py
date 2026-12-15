"""Matched comparisons on whole printed pages. No dev examples or reference joins."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
import math
import os
import sys
import torch
from safetensors.torch import save_file, load_file
from radial.ilm import prediction as task
from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from research import train_stream_parallel as earlier
from research.stream_runtime import job
from research.stream_legend import read, write, sha
from research.train_stream_corpus import energy
from research.emit_stream_inline import cpu, receipt

PUB = Path("evidence/stream-v1/jepa/")
PRIVATE = Path(".local/stream-v1/jepa/")
PLAN = "9b53a65a1036e8ba92e603ae4e05ec5f225f4381c8a08e472e3231e54a49a9c1"
PARENT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
COURSE = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
REG = PUB / "jobs.json"
SEEDS = (604107, 604108, 604109)
FILES = (
    *earlier.CODES,
    "radial/ilm/__init__.py",
    "radial/ilm/prediction.py",
    "research/train_ilm_prediction.py",
    "research/train_stream_parallel.py",
    "research/prepare_stream_parallel.py",
    "research/enroll_stream_parallel.py",
    "radial/stream_attention_transfer.py",
)
tools = earlier.earlier
FITS = tuple(f"{k}-{s}" for s in SEEDS for k in task.MODES)


def manifest():
    if not __debug__ or sha(PUB / "protocol.md") != PLAN or sha(earlier.REG) != COURSE:
        raise ValueError("Require the published protocol and paired course")
    original = read(earlier.REG)
    assert original == earlier.manifest(original["compiled"])
    evidence = tools.document("find", "shift", PARENT, original["earlier"], sha(tools.ADMISSION))
    with torch.random.fork_rng(devices=[]):
        learner = task.Predictor(Selector("shift"))

    def size(net):
        return sum(t.numel() for t in net.parameters())

    assert size(learner.reader) == 381666 and size(learner.head) == 16704
    return dict(
        protocol=PLAN,
        course=COURSE,
        source=original["compiled"],
        codes={k: sha(k) for k in FILES},
        start=PARENT,
        tensors=evidence["final"],
        schedule=original["total"],
        reader=size(learner.reader),
        predictor=size(learner.head),
        training=size(learner),
        modes=list(task.MODES),
        seeds=list(SEEDS),
        mask=dict(width=task.BLOCK, chance=0.25, seed="2^20 * seed + step"),
        factor=task.COEFFICIENT,
        ema=task.DECAY,
        floor=task.FLOOR,
        rate=earlier.RATE,
        clip=1.0,
        probe="first 4 English and first 4 paired batches in order, fixed masks with seed 500331, final update",
    )


def register(pin):
    if pin != PLAN or REG.exists():
        raise FileExistsError(REG)
    start = perf_counter()
    cg = cpu()
    payload = manifest()
    write(REG, payload)
    print(sha(REG), payload["training"], receipt(cg, start), flush=True)


def prepare(reader, device, seed):
    torch.manual_seed(seed)
    reader.requires_grad_(True)
    learner = task.Predictor(reader).to(device).train()
    assert all(p.requires_grad for p in learner.reader.parameters())
    assert not any(p.requires_grad for p in learner.target.parameters())
    params = list(reader.parameters()) + list(learner.head.parameters())
    groups = [
        dict(params=[w for w in params if (w.ndim >= 2) == flag], weight_decay=0.1 if flag else 0.0)
        for flag in (False, True)
    ]
    opt = torch.optim.AdamW(
        groups, lr=earlier.RATE, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda"
    )
    # Predictor construction and random masks cannot change the supervised dropout stream.
    torch.manual_seed(seed)
    return learner, opt


def data(sources, i):
    plan, english, chinese = sources
    group, n, _, new = plan[i - 1]
    paired = group != "en"
    table = chinese if paired else english
    page, labels = table.get(n, earlier.interleave(new) if paired else new)
    return page, table.bank, labels, paired


def cover(page, paired, seed, i):
    g = torch.Generator(device=page.sizes.device).manual_seed(seed * 2**20 + i)
    return task.blocks(page.sizes, page.source.shape[1], paired, generator=g)


def update(learner, opt, batch, mode, seed, i, steps):
    page, bank, labels, pairs = batch
    hidden = cover(page, pairs, seed, i)
    for group in opt.param_groups:
        group["lr"] = earlier.RATE * earlier.lesson.step_size(i, steps)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bank.is_cuda):
        scores = learner.reader(page, bank)
        nll, base = earlier.objective(scores, labels, pairs, True)
        views = learner(page, bank, hidden, pairs, mode)
        objective, extra = task.losses(views)
        total = nll + task.COEFFICIENT * objective
    total.backward()
    reader_norm = torch.nn.utils.clip_grad_norm_(learner.reader.parameters(), 1.0, foreach=True)
    head_norm = torch.nn.utils.clip_grad_norm_(learner.head.parameters(), 1.0, foreach=True)
    record = torch.cat(
        (
            base,
            reader_norm.double().view(1),
            extra,
            head_norm.double().view(1),
            total.detach().double().view(1),
        )
    )
    torch._assert_async(torch.isfinite(record).all(), "Nonfinite training values")
    opt.step()
    learner.advance()
    return record


def describe(x, n):
    base = earlier.measured(x[:9], n)
    count, correct, distractor, tiny, norm, total = x[9:].tolist()
    return base | dict(
        masked=int(count),
        at_target=correct / count,
        at_control=distractor / count,
        below_floor=int(tiny),
        predictor_gradient=norm / n,
        joint_loss=total / n,
    )


def moments(x):
    # Effective rank of centered covariance, true zero spectrum has rank zero.
    x = x.detach().cpu().double()
    assert x.ndim == 2 and torch.isfinite(x).all()
    m = x.mean(dim=0)
    y = x - m
    s = torch.linalg.eigvalsh(y.T @ y / len(x)).clamp_min(0)
    mass = float(s.sum())
    p = s[s > 0] / mass if mass else s[:0]
    return dict(
        n=len(x),
        width=x.shape[1],
        effective_rank=math.exp(float(-p.log() @ p)) if mass else 0.0,
        mean_norm=float(m.norm()),
        centered_energy=mass,
        largest=float(s[-1]),
    )


@torch.no_grad()
def probe(learner, sources):
    learner.eval()
    out = {}
    for flag, name in ((False, "english"), (True, "paired")):
        ids = [i for i, (group, *_) in enumerate(sources[0], 1) if (group != "en") == flag][:4]
        vectors = []
        for i in ids:
            page, bank, _, pairs = data(sources, i)
            h = cover(page, pairs, 500331, i)
            view = learner(page, bank, h, pairs, "effect")
            # Scramble hidden IDs and all location-match planes. Student must be invariant.
            fake = page._replace(source=page.source.masked_fill(h, 0), layout=page.layout.clone())
            fake.layout[..., 8:] = 0
            a = task.masked_states(learner.reader, page, bank, h)
            b = task.masked_states(learner.reader, fake, bank, h)
            assert torch.equal(a, b)
            vectors.append(tuple(x[h].cpu() for x in view[:-1]))
        pred, target, other = (torch.cat(x) for x in zip(*vectors, strict=True))
        out[name] = dict(
            batches=ids,
            prediction=moments(pred),
            effect=moments(target),
            invariant=True,
            true=float(task.cosine(pred, target).mean()),
            displaced=float(task.cosine(pred, other).mean()),
        )
    return out


def paths(name):
    if name not in FITS:
        raise ValueError("Unregistered condition")
    return PUB / "fits" / (name + ".json"), PRIVATE / "fits" / name


def authenticate(pin, name, terminal):
    out, folder = paths(name)
    if not __debug__ or sha(REG) != pin or not terminal or sha(out) != terminal:
        raise ValueError("Missing final registration or digest")
    r = read(out)
    assert r["name"] == name and r["registration"] == pin and r["initial"] == read(REG)["tensors"]
    assert r["steps"] == read(REG)["schedule"]["steps"] and r["file"] == str(
        folder / "weights.safetensors"
    )
    assert sha(r["file"]) == r["weights"] and r["history"] == sha(folder / "history.json")
    assert (
        r["cursor"] == sha(folder / "cursor.json")
        and sha(folder / read(folder / "cursor.json")["file"]) == r["checkpoint"]
    )
    return r


def guard(start):
    usage = earlier.guard(start)
    assert usage["allocated"] < 14 * 2**30 and not usage["swap"]
    return usage


def train(pin, *runs):
    start = perf_counter()
    if (
        not __debug__
        or not pin
        or sha(REG) != pin
        or not runs
        or len(set(runs)) != len(runs)
        or any(paths(name)[0].exists() for name in runs)
    ):
        raise ValueError("Require one new condition per assigned device")
    with job(0.56) as owner:
        assert len(runs) == owner.world and torch.get_num_threads() == 1
        name = runs[owner.rank]
        mode, seed = name.split("-")
        seed = int(seed)
        dest, folder = paths(name)
        record = read(REG)
        assert record == manifest()
        base = Reader.load("shift", PARENT, device=owner.device).layer
        initial = tools.signature(base)
        assert record["tensors"] == initial
        source = earlier.prepare(read(earlier.plan.REPORT), owner.device)
        learner, opt = prepare(base, owner.device, seed)
        tags = dict(
            name=name,
            registration=pin,
            initial=initial,
            torch=str(torch.__version__),
            total=len(source[0]),
        )
        assert tags["total"] == record["schedule"]["steps"]
        if folder.exists():
            state = tools.resume(folder, learner, opt, tags)
        else:
            folder.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        owner.barrier()
        session = dict(
            invocation=os.environ["INVOCATION_ID"],
            start=state["step"],
            rank=owner.rank,
            device=owner.gpus[owner.rank],
            batch=list(runs),
            board_before=energy([owner.gpus[owner.rank]]),
        )
        state["runs"].append(session)
        torch.cuda.synchronize()
        since = perf_counter()
        acc = None
        for i in range(state["step"] + 1, tags["total"] + 1):
            v = update(learner, opt, data(source, i), mode, seed, i, tags["total"])
            acc = v if acc is None else acc + v
            if i % 128 and i != tags["total"]:
                continue
            summary = describe(acc, i - state["step"])
            now = guard(start)
            end = perf_counter()
            state["history"].append(
                dict(**summary, step=i, first=state["step"] + 1, seconds=end - since)
            )
            state["step"] = i
            acc = None
            print(
                name,
                i,
                round(summary["nll"], 5),
                round(summary["exact"], 4),
                round(summary["at_target"], 4),
                round(end - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                torch.cuda.synchronize()
                tools.save(folder, learner, opt, state)
                write(folder / "progress.json", state["history"][-1])
            since = perf_counter()
        torch.cuda.synchronize()
        session["board_after"] = energy([owner.gpus[owner.rank]])
        snap = read(folder / "cursor.json")
        assert snap["step"] == tags["total"] == state["step"] and snap["tensors"] == tools.signature(
            learner
        )
        assert sum(x["questions"] for x in state["history"]) == record["schedule"]["presentations"]
        owner.barrier()
        check = probe(learner, source)
        final = tools.signature(base)
        dest.parent.mkdir(exist_ok=True, parents=True)
        f = folder / "weights.safetensors"
        save_file(tools.weights(base), str(f))
        restored = Selector("shift")
        restored.load_state_dict(load_file(str(f)), strict=True)
        assert tools.signature(restored) == final
        h = folder / "history.json"
        write(h, state["history"])
        owner.barrier()
        receipt_data = dict(
            **tags,
            steps=state["step"],
            file=str(f),
            weights=sha(f),
            history=sha(h),
            cursor=sha(folder / "cursor.json"),
            checkpoint=snap["checkpoint"],
            runs=state["runs"],
            probe=check,
            final=final,
            parameters=restored.dimensions(),
            bytes=f.stat().st_size,
            loss=state["history"][-1],
            train_seconds=sum(x["seconds"] for x in state["history"]),
            masks=sum(x["masked"] for x in state["history"]),
            cost=guard(start),
        )
        write(dest, receipt_data)
        print(name, sha(dest), receipt_data["train_seconds"], receipt_data["cost"], flush=True)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"train": train, "register": register}[command](*args)
