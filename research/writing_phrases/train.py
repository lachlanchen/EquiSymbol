"""One shared optical fit. Both faces use the same captured update graph."""

from __future__ import annotations
from copy import copy
from hashlib import sha256
import sys
import math
import numpy as np
from safetensors.torch import load, load_file, save
import torch
from equisymbol.visual_dialogue import phrase_writer as p
from research.follow_ink import machine
from research.stream_runtime import job
from research.surprising_ink.train import fingerprint
from . import study as s, material
from .study import c

EPOCHS = 12
BATCH = 384
TRIAL = 24
PEAKS = (0.00012, 0.001)
WEIGHTS = s.W / "writer.safetensors"


def inventory(data):
    return material.private_book(
        dict(np.load(s.FOLDER / "book.npz", allow_pickle=False))
    )


def make_books(book, device):
    return [p.Book.open(book, j, s.V, device) for j in range(2)]


class Buffer:
    """Use a common destination per entry in the loss, including equivalent aliases.

    Fill both face buffers before capture. The addresses of trainable inputs never
    change. At each boundary replace their contents outside the recorded graph.
    """

    def __init__(self, books):
        maximum = max(len(b.pixels) for b in books)
        width = max((b.aliases.shape[1] if b.aliases is not None else 1) for b in books)
        self.fields = ["pixels", "library", "closed", "recognised"]
        if width > 1:
            self.fields.append("aliases")
        self.stocks = []
        for b in books:
            v = copy(b)
            v.pixels = torch.zeros(
                (maximum, *b.pixels.shape[1:]), device=b.device, dtype=b.pixels.dtype
            )
            v.pixels[: len(b.pixels)].copy_(b.pixels)
            v.slots = torch.arange(b.terms, device=b.device)
            v.recognised = b.recognised[b.slots]
            v.closed = b.closed[b.slots]
            if width > 1:
                v.aliases = torch.full(
                    (b.terms, width), b.terms, device=b.device, dtype=torch.long
                )
                if b.aliases is None:
                    v.aliases[:, 0] = v.slots
                else:
                    v.aliases[:, : b.aliases.shape[1]] = b.aliases[b.slots]
            self.stocks.append(v)
        self.state = copy(self.stocks[0])
        for k in self.fields:
            setattr(self.state, k, getattr(self.state, k).clone())
        self.current = 0

    def select(self, idx):
        if idx != self.current:
            for k in self.fields:
                getattr(self.state, k).copy_(getattr(self.stocks[idx], k))
            self.current = idx


def shuffle(count):
    if count <= 0:
        raise ValueError("Empty training")
    batches = (count + BATCH - 1) // BATCH
    order = np.full((EPOCHS, batches * BATCH), -1, dtype="<i4")
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    for e in range(EPOCHS):
        order[e, :count] = rng.permutation(count)
    return order.reshape(EPOCHS * batches, BATCH)


def schedule(step, total):
    warm = math.ceil(total * 0.05)
    if step <= warm:
        return step / warm
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def parameter_groups(net, lr):
    groups = []
    for j in range(2):
        selected = [
            v for k, v in net.named_parameters() if k.startswith("reader.") == (j == 0)
        ]
        for matrix in (True, False):
            groups.append(
                dict(
                    params=[m for m in selected if (m.ndim >= 2) == matrix],
                    weight_decay=0.1 if matrix else 0.0,
                    lr=lr[j],
                )
            )
    assert {id(p) for group in groups for p in group["params"]} == {
        id(p) for p in net.parameters()
    }
    return groups


def stream(device, meta, rehearsal):
    with np.load(s.FOLDER / "course.npz", allow_pickle=False) as data:
        x = data["x"].astype(np.int32)
        y = data["y"].astype(np.int64)
    labels = meta["phrases"]
    n = meta["screen"]["retained"]
    assert y.shape == (n,) and x.shape == (2, n, 64) and n > TRIAL * BATCH
    assert x.max() <= s.V and x.min() >= 0 and not x[:, :, 30:34].any()
    assert y.min() == 0 and y.max() + 1 == labels and len(set(y.tolist())) == labels
    indices = shuffle(n)
    nsteps = len(indices)
    per = nsteps // EPOCHS
    plan = np.arange(nsteps)
    if rehearsal:
        # Include the actual final minibatch, switch twice and use the other
        # face on its own short batch too. Nothing learned here survives.
        plan = np.r_[0:8, per - 1 : per + 7, 2 * per - 1 : 2 * per + 7]
        assert len(plan) == TRIAL
    order = indices[plan]
    faces = (plan // per) % 2
    assert set(faces.tolist()) == {0, 1}
    return (
        tuple(torch.as_tensor(z, device=device) for z in (x, y, order)),
        faces.tolist(),
        dict(
            n=n,
            rows=int((order >= 0).sum()),
            order=sha256(indices.tobytes()).hexdigest(),
            schedule=sha256(plan.astype("<i4").tobytes()).hexdigest(),
            final_size=(n - 1) % BATCH + 1,
            total=nsteps,
            epochs=EPOCHS,
            batch=BATCH,
            steps=len(order),
            peaks=PEAKS,
        ),
    )


@torch.no_grad()
def roundtrip(net, raw, book, books, examples):
    expected = fingerprint(net)
    restored = p.Writer(len(book["names"]))
    restored.load_state_dict(load(raw))
    restored.eval()
    assert fingerprint(restored) == expected
    check = []
    cpu = make_books(book, "cpu")
    reduced = p.Writer(len(book["names"]), with_table=False)
    reduced.load_state_dict(
        {k: v for k, v in restored.state_dict().items() if not k.startswith("table.")}
    )
    reduced.eval()
    net.eval()
    for f, b in enumerate(cpu):
        x = examples[f].cpu()
        output = restored(x, b)
        original = net(examples[f], books[f])
        repeat = restored(x, b, restored.eye(b))
        sparse = reduced(x, b)
        for a, z in zip(output, repeat, strict=True):
            assert torch.equal(a, z) and a.isfinite().all()
        for a, z in zip(output, sparse, strict=True):
            if z is not None:
                assert torch.equal(a, z)
        differences = [
            float((v.cpu() - w).abs().max())
            for w, v in zip(output, original, strict=True)
        ]
        if max(differences) > 0.005:
            raise ValueError(differences)
        auto = p.top(p.posterior(output, b), b)
        opt = p.top(p.posterior(original, books[f]), books[f])
        assert torch.equal(auto["mixture"], p.top(p.posterior(sparse, b), b)["mixture"])
        check.append(
            dict(
                max_error=differences,
                cases=len(x),
                exact={
                    k: int((auto[k] == opt[k].cpu()).all(-1).sum()) for k in p.METHODS
                },
            )
        )
    return check


def fitting(meta, device, rehearsal, trial):
    (x, y, order), faces, plan = stream(device, meta, rehearsal)
    book = inventory(meta)
    books = make_books(book, device)
    torch.manual_seed(s.SEED)
    model = p.Writer(meta["phrases"])
    prior = s.old.WEIGHTS / "meaning.safetensors"
    c.check(prior, c.read(s.old.prior.path("meaning"), s.old.READER)["weights"])
    model.reader.load_state_dict(load_file(prior))
    model.to(device).train()
    sizes = model.inventory()
    initial = fingerprint(model)
    assert sizes["reader"] == 17914496
    if trial is not None:
        assert (
            initial == trial["initial"]
            and sizes == trial["parameters"]
            and plan["order"] == trial["plan"]["order"]
        )
        assert trial["discarded"] and trial["plan"]["steps"] == TRIAL
    print("plan", plan, "sizes", sizes, flush=True)
    buffer = Buffer(books)
    lr = [torch.zeros((), device=device) for _ in PEAKS]
    rates = torch.tensor(
        [
            [schedule(j + 1, plan["total"]) * a for a in PEAKS]
            for j in range(len(faces))
        ],
        device=device,
    )
    opt = torch.optim.AdamW(
        parameter_groups(model, lr),
        lr=PEAKS[0],
        betas=(0.90, 0.95),
        fused=True,
        capturable=True,
    )
    input_slot = torch.empty((BATCH, 64), dtype=x.dtype, device=device)
    target_slot = torch.empty((BATCH,), dtype=y.dtype, device=device)
    mask = torch.zeros(BATCH, device=device)
    totals = torch.zeros(8, device=device, dtype=torch.float64)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            data = model(input_slot, buffer.state)
        losses = p.observe(data, buffer.state, target_slot)
        counted = (losses * mask[:, None]).sum(0)
        n = mask.sum()
        loss = counted.sum() / n
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
        with torch.no_grad():
            active = (data.gate.sigmoid() * mask).sum()
            totals[:4].add_(counted.detach())
            totals[4:].add_(torch.stack((norm, n, active, norm.new_ones(()))))

    history = []
    stream0 = torch.cuda.Stream(device=device)
    stream0.wait_stream(torch.cuda.current_stream())
    initial_board = machine.sample(0)
    start = machine.now()
    first = 0
    nsteps = plan["steps"]
    with torch.cuda.stream(stream0):
        graph = torch.cuda.CUDAGraph()
        for j, f in enumerate(faces):
            buffer.select(f)
            selected = order[j]
            slots = selected.clamp_min(0)
            input_slot.copy_(x[f].index_select(0, slots))
            target_slot.copy_(y.index_select(0, slots))
            mask.copy_(selected >= 0)
            lr[0].copy_(rates[j, 0])
            lr[1].copy_(rates[j, 1])
            if j < 4:
                step()
            else:
                if j == 4:
                    with torch.cuda.graph(graph, stream=stream0):
                        step()
                graph.replay()
            if (
                j in (0, 3, 4, nsteps - 1)
                or (j + 1) % 500 == 0
                or (j + 1 < nsteps and faces[j] != faces[j + 1])
            ):
                values = totals.tolist()
                steps = j + 1 - first
                rows = int(values[5])
                assert steps == int(values[-1]) and rows > 0
                if not all(map(math.isfinite, values)):
                    raise FloatingPointError(j + 1)
                assert all(
                    abs(float(a) - schedule(j + 1, plan["total"]) * peak) < 1e-9
                    for a, peak in zip(lr, PEAKS)
                )
                entry = dict(
                    first=first + 1,
                    last=j + 1,
                    rows=rows,
                    face=f,
                    losses={k: v / rows for k, v in zip(p.METHODS, values[:4])},
                    norm=values[4] / steps,
                    gate=values[6] / rows,
                    time_s=machine.now() - start,
                )
                history.append(entry)
                print(
                    j + 1,
                    f,
                    round(entry["time_s"], 2),
                    *(round(v, 5) for v in entry["losses"].values()),
                    flush=True,
                )
                totals.zero_()
                first = j + 1
    torch.cuda.current_stream().wait_stream(stream0)
    duration = machine.now() - start
    end = machine.sample(0)
    assert len(opt.state) == len(list(model.parameters()))
    assert {int(d["step"]) for d in opt.state.values()} == {nsteps}
    assert sum(v["rows"] for v in history) == plan["rows"]
    if not rehearsal:
        assert all(
            sum(v["rows"] for v in history if v["face"] == g) == plan["n"] * 6
            for g in range(2)
        )
    terminal = fingerprint(model)
    assert terminal != initial
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    assert all(
        v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()
    )
    raw = save(state)
    checked = roundtrip(model, raw, book, books, x[:, :16])
    report = dict(
        plan=plan,
        initial=initial,
        parameters=sizes,
        total=sum(sizes.values()),
        retained=sum(sizes.values()) - sizes["table"],
        discarded=rehearsal,
        version=str(torch.__version__),
        learned=terminal,
        history=history,
        roundtrip=checked,
        train_s=duration,
        precision="bf16-mixed",
        power=dict(
            start=initial_board, end=end, joules=machine.consumed(initial_board, end)
        ),
    )
    if not rehearsal:
        report.update(
            weights=c.install(WEIGHTS, lambda f: f.write(raw)), serialized=len(raw)
        )
    return report


def main(mode, source, *rehearsal):
    if mode not in ("trial", "fit") or len(rehearsal) != int(mode == "fit"):
        raise ValueError("Training command")
    now = s.begin(mode, True)
    meta, b = s.material(source)
    b |= s.bind(
        s.D / "train.py",
        s.M / "phrase_writer.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
        "research/surprising_ink/train.py",
    )
    trial = None
    if WEIGHTS.exists():
        raise FileExistsError(WEIGHTS)
    if rehearsal:
        trial, pre = s.load("trial", rehearsal[0])
        assert trial["material"] == source and b.items() <= pre.items()
        b |= pre
    with job(0.94) as owner:
        assert owner.gpus == (0,)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        data = fitting(meta, owner.device, mode == "trial", trial)
        torch.cuda.synchronize()
        gpu = owner.usage()
    s.finish(
        mode,
        now,
        b,
        material=source,
        trial=next(iter(rehearsal), None),
        gpu=gpu,
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
