"""Matched comparisons on whole printed pages. No dev examples or reference joins."""

from __future__ import annotations
from time import perf_counter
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


import numpy as np
from research import train_ilm_prediction as previous
from research import ilm_mentor_targets as mentor
from radial.ilm.mentor import Mentor, MODES, match, WIDTH

PUB = mentor.pages.PUBLIC
PRIVATE = mentor.pages.PRIVATE
PLAN = mentor.pages.PLANNED
COURSE, PARENT = previous.COURSE, previous.PARENT
REG = PUB / "jobs.json"
SEEDS = previous.SEEDS
tools = earlier.earlier
FITS = tuple(f"{k}-{s}" for s in SEEDS for k in MODES)
FILES = (*previous.FILES, "research/train_ilm_mentor.py", *mentor.CODE)


def manifest(external):
    doc = mentor.verify(external)
    inputs = mentor.pages.verify(doc["pages"])
    if doc["requests"] != inputs["requests"] or not doc["empty"] < doc["marks"]:
        raise ValueError("Invalid mentor cache")
    info = previous.manifest()
    with torch.random.fork_rng(devices=[]):
        learner = Mentor(Selector("shift"))
        sizes = {
            name: sum(v.numel() for v in model.parameters())
            for name, model in (("teacher_head", learner.head), ("deployed", learner.reader))
        }
    assert sizes == {"teacher_head": 16704, "deployed": 381666}
    return dict(
        protocol=PLAN,
        course=COURSE,
        teacher=external,
        codes={p: sha(p) for p in FILES},
        source=info["source"],
        start=PARENT,
        tensors=info["tensors"],
        schedule=info["schedule"],
        parameters=sizes,
        seeds=list(SEEDS),
        modes=list(MODES),
        mask=info["mask"],
        factor=task.COEFFICIENT,
        rate=earlier.RATE,
        clip=1.0,
        probe="first four training batches with paired impressions, seed 500331",
    )


def register(plan, external):
    if plan != PLAN or REG.exists():
        raise FileExistsError(REG)
    start = perf_counter()
    cg = cpu()
    payload = manifest(external)
    write(REG, payload)
    print(sha(REG), payload["schedule"], receipt(cg, start), flush=True)


class Aligned:
    def __init__(self, roster, device):
        base = np.load(mentor.FIRST, allow_pickle=False)
        state = np.memmap(mentor.VALUES, "<f2", "c").reshape(-1, WIDTH)
        self.load(base, roster, state, device)

    def load(self, base, roster, state, device):
        if len(roster) != 2 * len(base) or not len(base) or state.shape[1] != WIDTH:
            raise ValueError("Invalid cached corpus")
        p = np.argsort(base)
        lengths = roster["page"][::2].astype(np.int64)
        if not np.array_equal(
            base[p], np.concatenate(([0], np.cumsum(lengths[p])[:-1]))
        ) or lengths.sum() != len(state):
            raise ValueError("Targets must form a partition")
        for name in ("page", "question"):
            if not np.array_equal(roster[name][::2], roster[name][1::2]):
                raise ValueError("Incompatible impressions")
        self.base = torch.from_numpy(np.repeat(base, 2)).to(device)
        self.values = torch.from_numpy(state).to(device)

    def batch(self, addresses, page):
        idx = torch.as_tensor(addresses, device=self.values.device, dtype=torch.long)
        offset = self.base[idx, None]
        q, n = page.sizes.long().split(1, dim=1)
        pos = torch.arange(page.source.size(1), device=idx.device)[None] - q
        keep = (pos >= 0) & (pos < n)
        at = (pos + offset).masked_fill(~keep, 0)
        return self.values[at].masked_fill(~keep[..., None], 0)


def prepare(reader, device, seed):
    torch.manual_seed(seed)
    reader.requires_grad_(True)
    learner = Mentor(reader).to(device).train()
    assert all(p.requires_grad for p in learner.reader.parameters())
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
    plan, english, chinese, cache = sources
    group, n, _, new = plan[i - 1]
    paired = group != "en"
    table = chinese if paired else english
    ids = earlier.interleave(new) if paired else new
    page, labels = table.get(n, ids)
    return page, table.bank, labels, cache.batch(ids, page) if paired else None


def update(learner, opt, batch, mode, seed, i, steps):
    page, bank, labels, target = batch
    pairs = target is not None
    if mode not in MODES:
        raise ValueError("Unknown condition")
    for group in opt.param_groups:
        group["lr"] = earlier.RATE * earlier.lesson.step_size(i, steps)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bank.is_cuda):
        scores = learner.reader(page, bank)
        nll, base = earlier.objective(scores, labels, pairs, True)
        if pairs:
            hidden = previous.cover(page, True, seed, i)
            objective, extra = match(learner(page, bank, hidden, target, mode))
            total = nll + task.COEFFICIENT * objective
        else:
            total = nll
            extra = base.new_zeros(5)
    total.backward()
    reader_norm = torch.nn.utils.clip_grad_norm_(learner.reader.parameters(), 1.0, foreach=True)
    head_norm = (
        torch.nn.utils.clip_grad_norm_(learner.head.parameters(), 1.0, foreach=True)
        if pairs
        else reader_norm.new_zeros(())
    )
    record = torch.cat(
        (
            base,
            reader_norm.double().view(1),
            extra,
            head_norm.double().view(1),
            total.detach().double().view(1),
        )
    )
    torch._assert_async(torch.isfinite(record).all(), "Nonfinite training record")
    opt.step()
    return record


def describe(x, n):
    base = earlier.measured(x[:9], n)
    count, score, other, off, mask, norm, total = x[9:].tolist()
    return base | dict(
        masked=int(mask),
        active=int(count),
        control=int(other),
        at_target=score / max(count, 1),
        at_control=off / max(other, 1),
        predictor_gradient=norm / n,
        joint_loss=total / n,
    )


@torch.no_grad()
def probe(learner, sources):
    learner.eval()
    ids = [i for i, (k, *_) in enumerate(sources[0], 1) if k != "en"][:4]
    vectors = []
    for i in ids:
        page, bank, _, z = data(sources, i)
        h = previous.cover(page, True, 500331, i)
        view = learner(page, bank, h, z, "hidden")
        assert torch.equal(z[0::2], z[1::2])
        fake = page._replace(source=page.source.masked_fill(h, 0), layout=page.layout.clone())
        fake.layout[..., 8:] = 0
        assert torch.equal(view.prediction, learner(fake, bank, h, z, "hidden").prediction)
        vectors.append(tuple(x[h].cpu() for x in view[:-1]))
    pred, target, other = (torch.cat(x) for x in zip(*vectors, strict=True))
    return dict(
        batches=ids,
        prediction=previous.moments(pred),
        effect=previous.moments(target),
        invariant=True,
        true=float(task.cosine(pred, target).mean()),
        displaced=float(task.cosine(pred, other).mean()),
    )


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
        assert record == manifest(record["teacher"])
        base = Reader.load("shift", PARENT, device=owner.device).layer
        initial = tools.signature(base)
        assert record["tensors"] == initial
        source = earlier.prepare(read(earlier.plan.REPORT), owner.device)
        source = (*source, Aligned(source[2].roster, owner.device))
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
