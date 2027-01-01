"""Check the transferred body and two-channel gradients. Set the training budget from training rows only."""

import gc
from hashlib import sha256
import sys
import time
import numpy as np
import torch

from equisymbol.following_ink import write
from . import study as s, initialize, course, bank, batches
from .study import c

BINDINGS = [s.E / (k + ".py") for k in ("model", "runs", "write")] + [
    s.R / (k + ".py") for k in ("preflight", "course", "bank", "initialize", "batches")
]
LIMITS = (4096, 3072, 2048)
LIMIT_S = 5 * 3600


def signature(model):
    d = sha256()
    for name, x in model.state_dict().items():
        d.update(name.encode("ascii") + b"\0")
        d.update(memoryview(x.detach().float().cpu().contiguous().numpy()))
    return d.hexdigest()


@torch.no_grad()
def check_body(net, table, inputs):
    from transformers import Qwen3Model, __version__

    reference = Qwen3Model.from_pretrained(
        s.CHECKPOINT,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    ids, letters, steps, labels = inputs
    n = int(steps[0, 0]) + 1
    first = ids[:1, :n]
    originals = torch.tensor([table["seed"][k] for k in first[0].tolist()]).t().long()
    assert torch.equal(reference.embed_tokens(originals), net.embedding(first).cpu())
    base = reference(originals, use_cache=False).last_hidden_state
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    ours = net.hidden(first)[0].cpu()
    diff = float((base - ours).abs().max())
    drift = float((base - ours).norm() / base.norm())
    assert drift < 0.0002 and torch.isfinite(ours).all(), (diff, drift)
    del reference
    # Exercise a padded batch, including its shorter examples. Each column
    # position predicts the same visible decision as a single full prefix.
    length = steps[:, 0].long() + 1
    width = int(length.max())
    mask = torch.arange(width, device=length.device)[None, :] < length[:, None]
    start = ids[:, :width] * mask
    page, decision = write.start(net, start, letters, length)
    full = net(ids, letters, steps)
    maximum = 0.0
    logits = 0.0
    checked = 0
    for j in range(min(12, labels.shape[1])):
        usable = labels[:, j] > 0
        visible = decision.masses()[1][:, 0]
        maximum = max(
            maximum,
            float((visible[usable] - full.masses()[1][:, j][usable]).abs().max()),
        )
        logits = max(
            logits,
            float((decision.logits[usable, 0] - full.logits[usable, j]).abs().max()),
        )
        checked += int(usable.sum())
        if j + 1 == labels.shape[1]:
            break
        page, decision = write.append(net, page, labels[:, j : j + 1])
    assert maximum < 0.001, (maximum, logits)
    torch.set_float32_matmul_precision(old)
    return dict(
        toolkit=__version__,
        first_positions=n,
        maximum=diff,
        relative=drift,
        cached_actions=checked,
        probability=maximum,
        logits=logits,
    )


def derivative():
    from equisymbol.following_ink.model import Decisions, Source

    torch.manual_seed(s.SEED)
    glyph = torch.randn(2, 3, 8, requires_grad=True)
    logits = torch.randn(2, 3, 4, requires_grad=True)
    weight = torch.randn(2, 3, requires_grad=True)
    label = torch.tensor([[2, 1, 4], [3, 5, 6]])
    keys = torch.tensor([[2, 2, 8, 4], [5, 2, 5, 4]])
    record = Decisions(
        glyph, weight, logits, Source(keys, None, keys.ne(0), keys.ne(0).any(-1))
    )
    first = record.nll(label)[0]
    args = (glyph, weight, logits)
    a = torch.autograd.grad(first, args)
    blank = weight.sigmoid()
    law = (1 - blank.unsqueeze(-1)) * glyph.softmax(-1)
    direct = logits.softmax(-1) * blank.unsqueeze(-1)
    table = torch.nn.functional.one_hot(keys - 1, 8).float()
    second = -(law + direct @ table).gather(-1, (label - 1)[:, :, None]).log().mean()
    b = torch.autograd.grad(second, args)
    error = max(float((p - q).abs().max()) for p, q in zip(a, b))
    assert error < 1e-6 and torch.allclose(first, second)
    return error


def create_sample(ix, data):
    # Four original training records. Take the widest first so the cache
    # comparison includes both complete and short sources.
    keys = np.flatnonzero(ix[:, course.IDENT] % 1024)[:4]
    rows = ix[keys]
    width = max(rows[:, course.SOURCE] + rows[:, course.TARGET] - 1)
    count = max(rows[:, course.TARGET])
    letters = max(rows[:, course.LETTERS])
    return batches.feed(data, rows, width, count, letters)


def measure(net, ix, data, cap):
    order, packed = batches.schedule(ix, cap)
    # Include the fullest batch, the longest span and the costliest target.
    tests = [int((packed[:, 0] * packed[:, k]).argmax()) for k in (1, 2, 3)]
    tests.append(int(packed[:, 1].argmax()))
    tests += list(range(24))
    offsets = np.cumsum(packed[:, 0]) - packed[:, 0]
    opt = batches.optimizer(net)
    stats = []
    start = 0.0
    torch.cuda.synchronize()
    for i, j in enumerate(tests):
        n, w, y, ink_length = map(int, packed[j])
        offset = offsets[j]
        if i == 8:
            torch.cuda.synchronize()
            start = time.perf_counter()
        inputs = batches.feed(data, ix[order[offset : offset + n]], w, y, ink_length)
        stats.append(batches.step(net, opt, inputs, 1e-3))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = torch.stack(stats)
    assert torch.isfinite(stats).all()
    seconds = elapsed / (len(tests) - 8)
    count = min(len(packed), int(LIMIT_S / seconds))
    assert count > 0
    return (
        order,
        packed,
        dict(
            cap=cap,
            trial=len(tests),
            seconds=elapsed,
            per_update_s=seconds,
            projected_s=seconds * len(packed),
            available=len(packed),
            selected=count,
            peak_allocated=torch.cuda.max_memory_allocated(),
            outliers=tests[:4],
            loss_bounds=[float(stats[:, 2].min()), float(stats[:, 2].max())],
        ),
    )


def main(pin):
    t, b = s.begin(
        "preflight",
        *BINDINGS,
        c.check(s.path("course"), pin),
        *[s.pretrain(name) for name in s.INHERITED],
        gpu=True,
    )
    doc = s.read("course", pin)
    table = c.read(s.file(s.read("bank", doc["bank"]), bank.FILE))
    ix, data = course.open_course(doc)
    board = s.earlier.energy.energy()
    assert torch.cuda.is_bf16_supported()
    derivative_error = derivative()
    net = initialize.create(table)
    initial = signature(net)
    desc = initialize.describe(net)
    checks = check_body(net, table, create_sample(ix, data))
    print("initial", initial, desc, checks, derivative_error, flush=True)
    skipped = []
    for cap in LIMITS:
        if skipped:
            gc.collect()
            torch.cuda.empty_cache()
            net = initialize.create(table)
            assert signature(net) == initial
        try:
            order, packed, perf = measure(net, ix, data, cap)
            break
        except torch.cuda.OutOfMemoryError:
            skipped.append(cap)
            print("insufficient space", cap, flush=True)
            net = None
    else:
        raise RuntimeError("No admissible batch size")
    assert signature(net) != initial
    del net
    gc.collect()
    print("sizing", perf, flush=True)
    n = int(packed[: perf["selected"], 0].sum())
    files = {
        batches.ORDER: c.install(
            s.W / batches.ORDER, lambda f: f.write(order.tobytes())
        ),
        batches.GROUPS: c.install(
            s.W / batches.GROUPS, lambda f: f.write(packed.tobytes())
        ),
    }
    send = ix[order[:n]]
    assert (send[:, course.IDENT] % 1024).all()
    schedule = dict(
        rows=n,
        targets=int(send[:, course.TARGET].sum()),
        inputs=int(send[:, course.SOURCE].sum()),
        training_sets=dict(
            zip(
                s.course.LABELS,
                np.bincount(send[:, course.COURSE], minlength=3).tolist(),
                strict=True,
            )
        ),
    )
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=pin,
        bank=doc["bank"],
        params=desc,
        initial=initial,
        sizing=perf,
        derivative_error=derivative_error,
        parity=checks,
        oom=skipped,
        schedule=schedule,
        files=files,
        torch=torch.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
