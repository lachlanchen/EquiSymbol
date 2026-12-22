"""Matched training. Keep the original fused Adam and input schedule.
In every update, only the paired-key path sees the opposite target book.
"""

import sys
import math
from safetensors.torch import load, load_file, save
import torch
from equisymbol.visual_dialogue import paired_letters as m, phrase_writer as p
from research.follow_ink import machine
from research.stream_runtime import job
from research.writing_phrases.train import (
    BATCH,
    TRIAL,
    PEAKS,
    Buffer,
    fingerprint,
    inventory,
    make_books,
    parameter_groups,
    schedule,
    stream,
)
from . import study as s
from .study import c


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
        output = m.dynamic(restored, x, b, cpu[1 - f])
        original = m.dynamic(net, examples[f], books[f], books[1 - f])
        repeat = restored(x, b, m.prepare(restored, cpu)[f])
        sparse = reduced(x, b, m.prepare(reduced, cpu)[f])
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


def fitting(meta, device, rehearsal, trial, control):
    (x, y, order), faces, plan = stream(device, meta, rehearsal)
    book = inventory(meta)
    books = make_books(book, device)
    torch.manual_seed(s.previous.SEED)
    model = p.Writer(meta["phrases"])
    prior = s.previous.old.WEIGHTS / "meaning.safetensors"
    c.check(
        prior,
        c.read(s.previous.old.prior.path("meaning"), s.previous.old.READER)["weights"],
    )
    model.reader.load_state_dict(load_file(prior))
    model.to(device).train()
    sizes = model.inventory()
    initial = fingerprint(model)
    assert sizes["reader"] == 17914496
    assert initial == control["initial"] and sizes == control["parameters"]
    assert c.orjson.loads(c.orjson.dumps(plan)) == control["plan"]
    if trial is not None:
        assert (
            initial == trial["initial"]
            and sizes == trial["parameters"]
            and plan["order"] == trial["plan"]["order"]
        )
        assert trial["discarded"] and trial["plan"]["steps"] == TRIAL
    print("plan", plan, "sizes", sizes, flush=True)
    m.check(books)
    buffer = Buffer(books)
    opposite = Buffer(books[::-1])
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
            data = m.dynamic(model, input_slot, buffer.state, opposite.state)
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
            opposite.select(f)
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
    ledger_keys = ["first", "last", "rows", "face"]

    def project(steps):
        return [[x[k] for k in ledger_keys] for x in steps]

    if project(control["history"]) != project(history):
        raise ValueError("Training trajectories used different examples")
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
        exposure_by_face={
            label: sum(h["rows"] for h in history if h["face"] == i)
            for i, label in enumerate(s.FACES)
        },
        groups=[
            dict(
                parameters=sum(v.numel() for v in g["params"]),
                decay=g["weight_decay"],
                betas=g["betas"],
            )
            for g in opt.param_groups
        ],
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
            weights=c.install(s.MODEL, lambda f: f.write(raw)), serialized=len(raw)
        )
    return report


def main(mode, material, old, plan, proof, *rehearsal):
    if (
        mode not in ("trial", "fit")
        or len(rehearsal) != int(mode == "fit")
        or (material, old, plan, proof) != (s.INVENTORY, s.BEFORE, s.PLAN, s.PROOF)
    ):
        raise ValueError("Invalid comparison")
    now = s.begin(mode, True)
    control, meta, b = s.sources()
    b |= s.bind(
        s.R / "train.py",
        s.previous.D / "train.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
        "research/surprising_ink/train.py",
    )
    trial = None
    if s.MODEL.exists():
        raise FileExistsError(s.MODEL)
    if rehearsal:
        trial, pre = s.read("trial", rehearsal[0])
        if trial["material"] != material or not b.items() <= pre.items():
            raise ValueError("Stale rehearsal")
        b |= pre
    else:
        control, pre = s.previous.load("trial", s.REHEARSAL)
        b |= pre
    with job(0.94) as owner:
        assert owner.gpus == (0,)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        data = fitting(meta, owner.device, mode == "trial", trial, control)
        torch.cuda.synchronize()
        gpu = owner.usage()
    s.save(
        mode,
        now,
        b,
        material=material,
        control=old,
        trial=next(iter(rehearsal), None),
        gpu=gpu,
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
