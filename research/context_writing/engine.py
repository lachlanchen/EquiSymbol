"""Corresponding local and contextual continuations of the full compact writer."""

from __future__ import annotations

from math import ceil, cos, pi
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import context_writing as writing
from research.glyph_context import train as learned
from research.glyph_law.student import emit as earlier, engine as student
from research.stream_legend import read, sha
from . import reserve as data


STEPS = 60280
ARMS = writing.MODES
TRIAL = data.PUBLIC / "trial.json"
PEAKS = dict(page=0.00012, decoder=0.00014, paint=0.00004, bridge=0.00045)
SPREAD = 128
TRIAL_SECONDS = 1800
ALLOWANCE = 18000
QUALIFY = 17100
SOURCES = (
    "equisymbol/context_writing.py",
    "equisymbol/visual_language.py",
    "equisymbol/context_reader.py",
    "research/context_writing/engine.py",
    "research/context_writing/reserve.py",
    "research/glyph_law/student/engine.py",
    "research/glyph_law/student/emit.py",
    "research/glyph_law/student/fit.py",
    "research/glyph_context/train.py",
    "research/glyph_context/learning.py",
    "radial/stream_visible_reply.py",
    "radial/stream_visual_encoder.py",
)


def codes():
    return dict(student=student.pins(), work={x: sha(x) for x in SOURCES})


def links(reservation, guide, shared, verification):
    info = data.approved(reservation)
    assert info["design"]["updates"] == STEPS
    writer = earlier.validated("guided", guide)
    assert sha(learned.TRIAL) == verification
    pub, local = learned.paths("shared")
    if sha(pub) != shared:
        raise ValueError("Supply the authenticated Shared reader")
    result = read(pub)
    assert result["job"]["arm"] == "shared" and result["job"]["trial"] == verification
    assert result["step"] == result["job"]["total"] == learned.PERIOD * read(learned.TRIAL)["traversals"]
    assert result["history"] == sha(local / "history.json")
    assert result["weights"] == sha(local / "weights.safetensors")
    return dict(
        panel=reservation,
        guided=guide,
        reader=shared,
        reader_trial=verification,
        writer_weights=writer,
        reader_weights=result["weights"],
        protocol=data.PROTOCOL,
        plan=info["design"],
        training_source=student.old.SOURCE,
        stage_offset=student.STEPS,
        torch=str(torch.__version__),
        rates=PEAKS,
        code=codes(),
    )


def batches(owner, meta):
    student.old.admit(owner)
    plan, note = data.schedule()
    assert note == meta["plan"]
    return student.old.Batches.open(plan, owner.device)


def original(device, meta):
    reader = learned.restore("shared", meta["reader"], meta["reader_trial"], device)
    source = student.LOCAL / "guided/writer.safetensors"
    assert sha(source) == meta["writer_weights"]
    with torch.random.fork_rng(devices=[]):
        writer = student.small.new_writer(student.src.pictures())
        writer.load_state_dict(load_file(str(source)), strict=True)
    assert student.src.state(writer) == read(student.PUBLIC / "guided/fit.json")["variant"]
    return writer.train().requires_grad_(True).to(device), reader


def optimizer(net):
    groups = {}
    for name, p in net.named_parameters():
        k = name.split(".")[0]
        part = (
            "bridge" if name.startswith("page.bridge.") else k if k in ("page", "paint") else "decoder"
        )
        if not p.requires_grad:
            raise ValueError("All pen parameters must receive updates")
        groups.setdefault((part, p.ndim >= 2), []).append(p)
    assert set(g for g, d in groups) == set(PEAKS)
    return torch.optim.AdamW(
        [
            dict(params=t, kind=k, weight_decay=0.08 if decay else 0.0)
            for (k, decay), t in groups.items()
        ],
        lr=0.0001,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=next(net.parameters()).is_cuda,
    )


def scale(i):
    if not 1 <= i <= STEPS:
        raise ValueError("Invalid training index")
    w = ceil(0.03 * STEPS)
    return i / w if i <= w else 0.54 + 0.46 * cos(pi * (i - w) / (STEPS - w))


def sample(stream, k, lane):
    x, y = stream.archive.pack(stream.plan, k, lane)
    seed = student.sched.SEED + 2 * (student.STEPS + k + 1) + lane
    b = student.learn.observe(x, y, stream.views, seed, training=True)
    actions = y[:, :, 0].reshape(-1)
    draw = np.flatnonzero(actions == student.learn.pen.DRAW)
    labels = stream.labels[y[:, :, 1].reshape(-1)[draw]]
    assert np.all(labels >= 0)
    index = torch.from_numpy(draw).to(stream.device, non_blocking=True)
    truth = torch.from_numpy(labels.astype(np.int64)).to(stream.device, non_blocking=True)
    return b, index, truth, int(np.count_nonzero(actions != student.learn.pen.IGNORE))


class Trainer:
    def __init__(self, stream, meta, arm, *, check=False):
        self.arm = arm
        self.data = stream
        net, self.reader = original(stream.device, meta)
        assert self.reader.fit == meta["reader_weights"]
        self.frozen = student.src.state_hash(self.reader.layer)
        if check:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                b, *_ = sample(stream, 0, 0)
                old = net.encode(b.pixels, b.roles)
        self.net = writing.bind(net, self.reader, arm)
        self.initial = student.src.state(self.net)
        assert self.initial["parameters"] == writing.PEN_SIZE
        assert not set(self.net.parameters()) & set(self.reader.layer.parameters())
        if check:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                new = self.net.encode(b.pixels, b.roles)
                assert all(torch.equal(a, c) for a, c in zip(old, new, strict=True))
        self.opt = optimizer(self.net)

    def unchanged(self):
        assert all(p.grad is None and not p.requires_grad for p in self.reader.layer.parameters())
        assert student.src.state_hash(self.reader.layer) == self.frozen
        assert self.net.page.request.encoder is self.reader.layer.encoder
        assert self.net.page.request.mode == self.arm
        return self.frozen

    def update(self, k):
        n = int(self.data.plan.batch[k]["active"])
        assert n > 0
        s = scale(k + 1)
        for group in self.opt.param_groups:
            group["lr"] = s * PEAKS[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        actual = draws = 0
        total = 0
        for lane in (0, 1):
            b, index, truth, valid = sample(self.data, k, lane)
            actual += valid
            draws += len(truth)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = student.old.categorical(self.net, b, index, truth)
            (loss * (1.0 / n)).backward()
            total = total + loss.detach().double()
            del loss, b
        assert n == actual
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        bridge = self.net.page.bridge.weight.grad.norm()
        stats = torch.stack([total, norm.double(), bridge.double()])
        torch._assert_async(torch.isfinite(stats).all(), "Invalid supervised total or gradient")
        self.opt.step()
        return stats, n, draws


def stress(worker, at, sequence):
    stress = []
    for k in at:
        t, n, d = worker.update(k)
        stress.append(
            dict(step=k, actions=n, draws=d, loss=t.tolist(), peak=torch.cuda.max_memory_allocated())
        )
    torch.cuda.synchronize()
    start = perf_counter()
    results = []
    active = draw = 0
    for k in sequence:
        t, n, d = worker.update(k)
        active += n
        draw += d
        results.append(t)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    tensor = torch.stack(results)
    assert tensor.shape == (SPREAD, 3) and torch.isfinite(tensor).all()
    assert tensor[:, 2].mean() > 0 and worker.net.page.bridge.weight.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in worker.net.parameters())
    assert len(worker.opt.state) == len(list(worker.net.parameters()))
    assert all(int(v["step"].item()) == len(at) + SPREAD for v in worker.opt.state.values())
    return dict(
        start_identical=True,
        initial=worker.initial,
        frozen=worker.unchanged(),
        discarded=student.src.state(worker.net),
        stress=stress,
        seconds=seconds,
        updates=len(sequence),
        actions=active,
        draws=draw,
        projection=seconds * STEPS / SPREAD,
        bridge_gradient=float(tensor[:, 2].mean().item()),
    )
