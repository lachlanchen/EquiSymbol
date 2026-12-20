"""Fit three read-only heads to the authenticated frozen prefix. No LM restore."""

from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
import math
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from equisymbol.visual_dialogue import visual_quote as v, lookback
from research.stream_runtime import job
from research.visual_dialogue import blocks, learn
from research.follow_ink import project, machine as m, freeze
from .study import SEED, ARMS, E, W, R, M, previous, start, publish, receipt, n_steps, c


def targets(rows, k):
    if len(rows) % 4:
        raise ValueError("Missing prompt")
    labels = torch.zeros(len(rows), k)
    sizes = []
    for j, row in enumerate(rows):
        ref = rows[j // 4 * 4]
        related = rows[j // 2 * 2]
        a, b = row["student"], ref["student"]
        obj = a["planes"][0]
        n = obj["n"]
        if (
            row["row"] != j
            or row["key"] != ref["key"]
            or obj != b["planes"][0]
            or row["id"] != related["id"]
            or row["locations"] != related["locations"]
            or row["mode"] != ("photo", "typed")[j % 2]
            or not row["locations"]
        ):
            raise ValueError("Different page, request or teacher")
        _, end = lookback.span(a["ids"], n)
        if a["ids"][: end + 1] != b["ids"][: end + 1] or end >= len(a["ids"]) - 1:
            raise ValueError("Different causal image prefix")
        if not j % 4:
            sizes.append(n)
        for addr in row["locations"]:
            for i, p in addr:
                if not 0 <= i < n or not 0 < p <= 1:
                    raise ValueError("Bad teacher cell")
                labels[j, i] += p / len(row["locations"])
    if not torch.allclose(labels.sum(1), torch.ones(len(rows)), atol=5e-6, rtol=0):
        raise ArithmeticError("Piece average is not normalized")
    return labels.view(-1, 4, k), torch.tensor(sizes)


def project_once(prefix, device):
    """Load only page segments and the final prompt vectors."""
    bank = project.Bank(prefix["projection"])
    steps, rows = bank.steps, bank.rows
    if len(rows) != 13888 or len(steps) != 868:
        raise ValueError("Incomplete training prefix")
    size = max(r["student"]["planes"][0]["n"] for r in rows)
    y, n = targets(rows, size)
    prior = torch.zeros(len(rows) // 4, size, 2048, device=device, dtype=torch.bfloat16)
    queries = torch.empty(len(rows), 2048, dtype=torch.bfloat16)
    seen = set()
    if len(prefix["files"]) != math.ceil(len(steps) / blocks.STRIDE):
        raise ValueError("Wrong number of files")
    for first in range(0, len(steps), blocks.STRIDE):
        seq = steps[first : first + blocks.STRIDE]
        name = blocks.file(first)
        with blocks.reader(project.MEM / name, prefix["files"][name], first, seq) as fd:
            for i, parts in enumerate(seq, first):
                for k, group in enumerate(parts):
                    idx = fd.get_tensor(blocks.key(i, k, "row")).tolist()
                    lengths = fd.get_tensor(blocks.key(i, k, "q")).tolist()
                    ref = fd.get_tensor(blocks.key(i, k, "teacher"))
                    x = fd.get_slice(blocks.key(i, k, "x"))
                    if idx != group or x.get_shape() != [
                        len(idx),
                        project.shape([rows[j] for j in idx]),
                        2048,
                    ]:
                        raise ValueError("Incorrect frozen batch")
                    for j, (ix, q) in enumerate(zip(idx, lengths, strict=True)):
                        prompt = rows[ix]["student"]
                        if ix in seen or q != len(prompt["ids"]):
                            raise ValueError("Address repeated or shifted")
                        final = x[j : j + 1, q - 1 : q, :].reshape(-1)
                        if final.dtype != torch.bfloat16 or not torch.equal(
                            final, ref[j]
                        ):
                            raise ValueError("Incorrect state for the first decision")
                        seen.add(ix)
                        queries[ix].copy_(final)
                        if ix % 4 == 0:
                            a, b = lookback.span(prompt["ids"], n[ix // 4].item())
                            page = x[j : j + 1, a:b, :].squeeze(0)
                            if b >= q or page.dtype != torch.bfloat16:
                                raise ValueError("Invalid page slice")
                            prior[ix // 4, : b - a].copy_(page)
        if first % 160 == 0:
            print("states", first, len(seen), flush=True)
    if len(seen) != len(rows) or not queries.isfinite().all():
        raise ValueError("Incomplete prompt collection")
    valid = torch.arange(size)[None, :] < n[:, None]
    return (
        prior,
        queries.view(-1, 4, 2048).to(device),
        y.to(device),
        valid.to(device),
    ), dict(
        requests=len(rows),
        pages=len(n),
        distinct_cells=int(n.sum()),
        page_cap=size,
        bytes=prior.numel() * 2 + queries.numel() * 2,
        first_row_by_page=True,
    )


def losses(head, q, page, valid, teacher):
    """The second loss sees the mean hidden vector only."""
    logits = head(q, page, valid)
    logp = logits.masked_fill(~valid[:, None, :], 0)
    pred = logits.exp()
    teacher_vector = (teacher @ page).detach()
    delta = pred @ page - teacher_vector
    kl = (teacher * (teacher.clamp_min(1e-30).log() - logp)).sum(-1)
    squared = delta.square().mean(-1)
    hit = (teacher.gather(-1, logits.argmax(-1, keepdim=True)) > 0).float()
    return torch.stack((kl.mean(), squared.mean(), hit.mean()))


def rate(j, total=n_steps):
    if not 1 <= j <= total:
        raise ValueError("Update outside the plan")
    warm = math.ceil(total / 20)
    if j <= warm:
        return 0.001 * j / warm
    return 0.00055 + 0.00045 * math.cos(math.pi * (j - warm) / (total - warm))


def order(n):
    if n % 8:
        raise ValueError("Missing paragraph")
    rng = np.random.Generator(np.random.PCG64(SEED))
    return np.concatenate([rng.permutation(n).reshape(-1, 8) for _ in range(8)])


def train(cache, names, initial, dest):
    prior, queries, y, valid = cache
    models = {arm: deepcopy(initial).train() for arm in names}
    opts = {
        arm: torch.optim.AdamW(
            m.parameters(), lr=rate(1), betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        for arm, m in models.items()
    }
    first = learn.digest(initial.state_dict())
    if any(learn.digest(model.state_dict()) != first for model in models.values()):
        raise ArithmeticError("Different initialization")
    seq = order(len(prior))
    if len(seq) != n_steps:
        raise ValueError("Incorrect presentation count")
    plan = c.digest(seq.astype("<u4").tobytes())
    steps = torch.from_numpy(seq).to(prior.device)
    logs = []
    t0 = m.now()
    for j, ids in enumerate(steps, 1):
        lr = rate(j)
        mask = valid.index_select(0, ids)
        h = v.center(prior.index_select(0, ids), mask)
        q = queries.index_select(0, ids)
        targets_here = y.index_select(0, ids)
        row = dict(step=j, lr=lr)
        for arm, model in models.items():
            opt = opts[arm]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            terms = losses(model, q, h, mask, targets_here)
            obj = {"place": terms[0], "predict": terms[1], "both": terms[0] + terms[1]}[
                arm
            ]
            obj.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            bits = terms.detach().tolist() + [grad.item()]
            if not all(map(math.isfinite, bits)):
                raise ArithmeticError("Invalid loss")
            row[arm] = bits
        logs.append(row)
        if j % 434 == 0:
            for arm in names:
                print(
                    "epoch",
                    j // 434,
                    arm,
                    np.mean([x[arm] for x in logs[-434:]], 0).round(5),
                    flush=True,
                )
    duration = m.now() - t0
    files = {}
    for arm, model in models.items():
        if not all(t.isfinite().all() for t in model.parameters()):
            raise ArithmeticError("Nonfinite projection")
        p = dest / (arm + ".safetensors")
        save_file({k: t.detach().cpu() for k, t in model.state_dict().items()}, p)
        files[arm] = c.sha(p)
    return dict(
        initial=first,
        order=plan,
        updates_each=len(logs),
        training_s=duration,
        files=files,
    ), logs


def run(source_pin, prefix_pin):
    tick = start("fit", budget=20)
    source = receipt("sources", source_pin)
    prefix = previous.receipt("prefix", prefix_pin)
    if prefix["bindings"] != freeze.bound():
        raise ValueError("Inconsistent frozen state")
    proj = previous.receipt("projection", prefix["projection"])
    if source["earlier"] != proj["sources"]:
        raise ValueError("Reservation and training differ")
    dest = W / "weights"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=W) as temp, job(0.78) as service:
        if len(service.gpus) != 1:
            raise RuntimeError("One device only")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        net = v.Head().to(service.device)
        n = sum(x.numel() for x in net.parameters())
        if n != 262144:
            raise ArithmeticError("Projection changed")
        directory = Path(temp) / "weights"
        directory.mkdir()
        before = m.sample(service.gpus[0])
        t0 = m.now()
        cache, details = project_once(prefix, service.device)
        details["read_s"] = m.now() - t0
        middle = m.sample(service.gpus[0])
        result, logs = train(cache, ARMS, net, directory)
        after = m.sample(service.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("GPU limit")
        directory.rename(dest)
    history = c.rows(E / "training.jsonl.gz", logs)
    publish(
        "fit",
        dict(
            **result,
            cache=details,
            sources=source_pin,
            prefix=prefix_pin,
            parameters_each=n,
            shared_prefix_s=prefix["cost"]["wall_s"],
            peak=peak,
            bytes_per_file={
                a: (dest / (a + ".safetensors")).stat().st_size for a in ARMS
            },
            measurements=[before, middle, after],
            rows=history,
            sampling_j=m.consumed(before, middle),
            training_j=m.consumed(middle, after),
        ),
        tick,
        [
            R / "fit.py",
            M / "visual_quote.py",
            M / "lookback.py",
            previous.R / "machine.py",
            previous.R / "freeze.py",
            previous.R / "project.py",
            c.R / "blocks.py",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
