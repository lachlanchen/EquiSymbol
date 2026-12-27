"""Matched context fitting, with and without the gradient from masked latent prediction."""

from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save, load_file
from equisymbol.ink_span import context as ctx, eye
from . import study as s, weights
from .study import c

LR = 2e-5
EPOCHS = 3
SIZE = 16


def rate(i, n):
    x = (i + 1) / n
    return LR * (x / 0.06 if x <= 0.06 else 1 - 0.95 * (x - 0.06) / 0.94)


def batches(book, seed):
    # Sort only inside groups of 512. Final short batches are retained.
    rng = np.random.Generator(np.random.PCG64(seed))
    for epoch in range(EPOCHS):
        order = rng.permutation(len(book))
        for j in range(0, len(book), 512):
            group = order[j : j + 512]
            n = book[group, 3] + book[group, 4]
            group = group[np.argsort(n, kind="stable")]
            for i in range(0, len(group), SIZE):
                batch = group[i : i + SIZE]
                length = int((book[batch, 3] + book[batch, 4]).max() + 3)
                yield epoch, batch, ((length + 7) // 8) * 8


def pack(rows, length, random):
    """Offsets of the visible positions and the independent missing blocks."""
    dev = rows.device
    i, view, base, q, p, left, right = rows.T[:, :, None].unbind(0)
    k = torch.arange(length, device=dev)[None, :]
    body = k - q - 2
    is_q = (k >= 1) & (k <= q)
    is_p = (body >= 0) & (body < p)
    visible = is_q | is_p
    relative = torch.where(is_q, k - 1, body + q)
    offsets = torch.where(visible, base + relative, 0)
    marker = torch.where(k == 0, 1, 2)
    labels = torch.cat((left + q + 2, right + q + 2), 1)
    group = body.clamp(min=0) // 8
    u = torch.rand((len(rows), 64), device=dev, generator=random)
    exists = torch.arange(64, device=dev)[None, :] * 8 < p
    selected = (u < 0.25) & exists
    # If the mask is empty, take the least uniform score among valid blocks.
    selected.scatter_(1, torch.where(exists, u, 2.0).argmin(1, keepdim=True), True)
    hidden = is_p & selected.gather(1, group)
    return dict(
        offsets=offsets,
        marker=marker,
        visible=visible,
        valid=is_p,
        segment=(body >= 0).long(),
        live=body <= p,
        labels=labels,
        hide=hidden,
    )


@torch.no_grad()
def inputs(g, bank, net, model, tokens, words):
    ids = g["offsets"]
    marks = g["marker"]
    clean = torch.where(g["visible"], tokens[ids], marks + 100)
    query = bank[ids]
    post = net.eye.read(query)
    v = post @ model.directions
    found = torch.where(g["visible"][..., None], v, model.marker[marks])
    return found, words[clean]


def pair(student, teacher, x, clean, g, mask, active, device="cuda"):
    args = g["segment"], g["live"]
    hide = g["hide"]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        with torch.no_grad():
            target, _ = teacher(clean, *args)
        _, endpoint = student(x, *args)
        allowed = endpoint.masked_fill(~g["valid"][..., None], -torch.inf)
        ce = F.cross_entropy(
            allowed.transpose(1, 2).reshape(-1, x.shape[1]), g["labels"].flatten()
        )
        with torch.set_grad_enabled(active):
            view = torch.where(hide[..., None], mask, x)
            y, _ = student(view, *args)
            errors = 1 - F.cosine_similarity(y.float(), target.float(), dim=-1)
            aux = (errors * hide).sum() / hide.sum()
        full = ce + aux if active else ce
    with torch.no_grad():
        correct = (allowed.argmax(1) == g["labels"]).all(1)
        info = torch.stack((ce.detach(), aux.detach(), correct.sum(), hide.sum()))
    return full, info


def state_id(model):
    h = sha256()
    for name, val in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_course(d):
    with np.load(
        c.check(s.TEACHING / "addresses.npz", d["files"]["addresses.npz"]),
        allow_pickle=False,
    ) as z:
        book = z["views"]
        teacher = z["teacher"]
    queries = np.fromfile(
        c.check(s.TEACHING / "queries.bin", d["files"]["queries.bin"]), dtype="<f4"
    ).reshape(-1, eye.DIM)
    assert (
        len(book) == d["counts"]["admitted"] * 2
        and len(teacher) == len(queries) == d["counts"]["positions"]
    )
    assert (book[:, 2] + book[:, 3] + book[:, 4])[-1] == len(teacher)
    assert (book[:, 2] + book[:, 3] + book[:, 4])[:-1].tolist() == book[1:, 2].tolist()
    return (
        book,
        torch.from_numpy(queries).cuda(),
        torch.from_numpy(teacher).long().cuda(),
    )


def main(mode, pin):
    assert mode in ("direct", "predict")
    t, b = s.begin(
        mode,
        s.file("course"),
        s.R / "fit.py",
        s.R / "weights.py",
        s.R / "alphabet.py",
        s.S / "eye.py",
        s.S / "context.py",
        s.EYE,
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    receipt = s.load("course", pin)
    scan = s.load("scan", receipt["scan"])
    meta = s.load("alphabet", scan["alphabet"])
    out = s.W / (mode + ".safetensors")
    assert not out.exists()
    seed = s.SEED + 1
    torch.manual_seed(seed)
    start = s.energy()
    book, queries, tokens = load_course(receipt)
    roster = torch.from_numpy(book).cuda()
    camera = weights.optical(scan).cuda()
    state = weights.get()
    student = weights.reader(state, meta)
    teacher = weights.context(state, range(12)).requires_grad_(False).cuda()
    words = state["bert.embeddings.word_embeddings.weight"].cuda()
    initial = state_id(student)
    student = student.cuda().train()
    del state
    params = list(student.reader.parameters())
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    n = EPOCHS * ((len(book) + SIZE - 1) // SIZE)
    epoch_count = [0] * EPOCHS
    order = sha256()
    trace = []
    log = []
    stamp = perf_counter()
    for k, (epoch, ix, width) in enumerate(batches(book, seed)):
        optim.param_groups[0]["lr"] = rate(k, n)
        epoch_count[epoch] += len(ix)
        order.update(np.asarray(ix, dtype="<i8").tobytes())
        g = pack(roster[torch.from_numpy(ix).cuda()], width, generator)
        x, clean = inputs(g, queries, camera, student, tokens, words)
        optim.zero_grad(set_to_none=True)
        loss, info = pair(
            student.reader, teacher, x, clean, g, student.marker[3], mode == "predict"
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        trace.append(torch.cat((info, norm.detach()[None])))
        if k == 0 or (k + 1) % 100 == 0 or k + 1 == n:
            vals = torch.stack(trace).float().cpu()
            if not torch.isfinite(vals).all():
                raise ArithmeticError("Training instability")
            rec = dict(
                step=k + 1,
                epoch=epoch + 1,
                elapsed=perf_counter() - stamp,
                updates=len(vals),
                span_nll=vals[:, 0].mean().item(),
                cosine_loss=vals[:, 1].mean().item(),
                joint=int(vals[:, 2].sum()),
                hidden=int(vals[:, 3].sum()),
                max_norm=float(vals[:, 4].max()),
            )
            log.append(rec)
            print(
                mode,
                rec["step"],
                "of",
                n,
                "nll",
                round(rec["span_nll"], 4),
                "cos",
                round(rec["cosine_loss"], 4),
                "sec",
                round(rec["elapsed"], 2),
                "peak MiB",
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
            trace = []
    assert k + 1 == n and epoch_count == [len(book)] * EPOCHS
    student = student.eval()
    with torch.inference_mode():
        prediction = student.reader(x, g["segment"], g["live"])[1].cpu()
    student = student.cpu()
    finish = state_id(student)
    assert finish != initial
    record = c.install(
        out,
        lambda f: f.write(
            save({k: v.contiguous() for k, v in student.state_dict().items()})
        ),
    )
    with torch.device("meta"):
        replica = ctx.Reader(meta["n"])
    replica.load_state_dict(load_file(out), assign=True)
    assert finish == state_id(replica)
    with torch.inference_mode():
        replay = replica.cuda().eval().reader(x, g["segment"], g["live"])[1].cpu()
    assert torch.equal(prediction, replay)
    print("restored", mode, record, weights.footprint(student), flush=True)
    s.publish(
        mode,
        t,
        b,
        course=pin,
        state=record,
        initial=initial,
        final=finish,
        order=order.hexdigest(),
        random_final=sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),
        seed=seed,
        steps=n,
        sizes=epoch_count,
        learning_rate=LR,
        auxiliary_weight=int(mode == "predict"),
        device=s.measure(start),
        file_bytes=out.stat().st_size,
        context=weights.footprint(student),
        optical=weights.footprint(camera),
        total=weights.footprint(student)["saved"] + weights.footprint(camera)["saved"],
        trainable=sum(x.numel() for x in params),
        logs=log,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
