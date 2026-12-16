"""Learn a 128-scalar query with the complete frozen visual model.

This module reads only the old book training partition. Development and
illustration calls, and their scorers, have distinct entry points.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from math import cos, pi, ceil
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import save_file

from radial.ilm.tokens import lexicon
from radial.stream_image_pointer import INTERVAL, marginal
from equisymbol.learned_query import (
    D,
    LIMIT,
    CHANNELS,
    index,
    width,
    geometry,
    score,
    Reader,
    optical,
    Query,
)
from research.stream_legend import EVIDENCE, ROOT, sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.answer_prediction.train import guard
from research.glyph_law.inputs import bounds

PUBLIC = EVIDENCE / "asking-with-ink"
PRIVATE = ROOT / "asking-with-ink"
DOC = EVIDENCE / "illustrated/referents/books.json"
INPUT = ROOT / "illustrated/referents/books"
READER = EVIDENCE / "glyph-context/shared.json"
MODEL = PUBLIC / "title.safetensors"
FIT = PUBLIC / "fit.json"
PREP = "085b948df262d4357c1130841298bdb0346379fa429c2c4a382db7b0acab811b"
PROTOCOL = "a5d9d2daf341a8dfec6637ad797acad3bcc9edb7637cf88d4a35a2f22334aa0b"
SEED = 603031
SIZE = 256
FILES = [
    "equisymbol/learned_query.py",
    "equisymbol/visual_moments.py",
    "equisymbol/visual_runs.py",
    "equisymbol/context_reader.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_image_pointer.py",
    "radial/stream_folio.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_actions.py",
    "radial/ilm/tokens.py",
    "research/asking_with_ink/train.py",
    "research/stream_runtime.py",
    "research/glyph_law/inputs.py",
    "research/answer_prediction/train.py",
    "research/train_stream_corpus.py",
    "research/stream_legend.py",
]


def require(file, pin):
    if not __debug__ or not pin or sha(file) != pin:
        raise ValueError("Missing or changed " + str(file))
    return read(file)


def source():
    info = require(DOC, PREP)
    letters = require(INPUT / "alphabet.json", info["alphabet"])
    assert len(letters) == len(set(letters)) == 28333
    return info, letters


def reader(pin, device):
    r = require(READER, pin)
    assert r["job"]["arm"] == "shared" and r["step"] == r["job"]["total"] == 14830
    assert r["parameters"] == 16_377_335
    return Reader.load(r["file"], arm="shared", checksum=r["weights"], device=device)


def binding(pin):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise RuntimeError("Require the registered comparison")
    info, letters = source()
    r = require(READER, pin)
    return dict(
        protocol=PROTOCOL,
        books=PREP,
        alphabet=info["alphabet"],
        fit=info["parts"]["fit"]["sha256"],
        shared=pin,
        reader=r["weights"],
        seed=SEED,
        batch=SIZE,
        dimension=D,
        code={p: sha(p) for p in FILES},
    )


def admission(start):
    r = guard(start)
    if r["wall_seconds"] > 2700:
        raise RuntimeError("Query measurement expired")
    return r


def digest(a):
    return sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


@dataclass
class Corpus:
    cells: np.ndarray
    rows: np.ndarray
    valid: np.ndarray | None = None


def check(corpus, num):
    # The original inclusive endpoints can lie in either input field. The
    # boundary is used only to validate training supervision.
    c, r, v = corpus.cells, corpus.rows, corpus.valid
    assert c.ndim == 1 and c.dtype == r.dtype == np.int32
    assert len(r) > 0 and r.ndim == 2 and r.shape[1] == 5
    assert c.min() >= 0 and c.max() < num
    assert np.all((r[:, 1] >= 1) & (r[:, 1] <= LIMIT))
    assert np.all((r[:, 2] >= 1) & (r[:, 2] <= r[:, 1]))
    assert r[0, 0] == 0 and np.all(r[1:, 0] == r[:-1, 0] + r[:-1, 1])
    assert r[-1, 0] + r[-1, 1] == len(c)
    if v is None:
        return
    assert v.ndim == 2 and v.shape[1] == 2 and v.dtype == np.int32
    assert (r[:, 4] > 0).all() and r[0, 3] == 0
    assert (r[1:, 3] == r[:-1, 3] + r[:-1, 4]).all() and r[-1, 3] + r[-1, 4] == len(v)
    assert np.all((v[:, 0] >= 0) & (v[:, 1] >= v[:, 0]) & (v[:, 1] - v[:, 0] < INTERVAL))
    # One title at multiple positions. Verify that every credited address
    # has the same image sequence in its source and occurs only once.
    for offset in range(0, len(r), 65536):
        part = r[offset : offset + 65536]
        j = np.repeat(np.arange(len(part)), part[:, 4])
        begin = part[0, 3]
        last = begin + len(j)
        a, b = v[begin:last].T
        assert ((b < part[j, 1]) & ((b < part[j, 2]) | (a >= part[j, 2]))).all()
        assert np.all((np.diff(j) != 0) | (np.diff(a) > 0))
        more = np.flatnonzero(part[j, 3] != np.arange(begin, last))
        if not len(more):
            continue
        src = part[j[more], 0]
        u, w = v[part[j[more], 3]].T
        assert np.array_equal(w - u, (b - a)[more])
        for k in range(int((w - u).max() + 1)):
            take = w - u >= k
            assert np.array_equal(c[(src + u + k)[take]], c[(src + a[more] + k)[take]])


def training():
    info, letters = source()
    path = INPUT / "fit.npz"
    s = info["parts"]["fit"]
    if sha(path) != s["sha256"]:
        raise ValueError("Changed fit requests")
    with np.load(path, allow_pickle=False) as z:
        corpus = Corpus(z["cells"], z["row"], z["valid"])
    check(corpus, len(letters))
    assert (
        len(corpus.rows) == s["requests"] == 2651441 and len(corpus.cells) == s["positions"] == 120801573
    )
    return corpus, letters


def schedule(lengths, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    batches = []
    bucket = (lengths + 32) // 32
    for h in np.unique(bucket):
        ids = np.flatnonzero(bucket == h).astype("<i4")
        if seed is not None:
            rng.shuffle(ids)
        for j in range(0, len(ids), SIZE):
            batches.append((int(h * 32), ids[j : j + SIZE]))
    if seed is not None:
        rng.shuffle(batches)
    order = np.concatenate([x[1] for x in batches])
    assert np.array_equal(np.sort(order), np.arange(len(lengths)))
    desc = np.asarray([(n, len(idx)) for n, idx in batches], "<i4")
    bounds = np.cumsum([0] + [len(idx) for n, idx in batches]).tolist()
    return (
        [(n, b, e) for b, e, (n, _) in zip(bounds[:-1], bounds[1:], batches, strict=True)],
        order,
        dict(
            addresses=digest(order),
            shape=digest(desc),
            batches=len(desc),
            examples=len(order),
            positions=int(lengths.sum()),
            padded=int((desc[:, 0].astype(np.int64) * desc[:, 1]).sum()),
        ),
    )


def layouts():
    array = np.zeros((LIMIT + 1, width(LIMIT), CHANNELS), np.float32)
    for n in range(1, LIMIT + 1):
        array[n, : width(n)] = geometry(n)
    return torch.from_numpy(array)


@torch.no_grad()
def physical(model, letters):
    # Rebuild the private alphabet as pictures, then drop all their labels.
    spelling = lexicon().alphabet.spelling
    rows = []
    key = sha256()
    for i in range(0, len(letters), 512):
        cells = [spelling.cell(c).anonymous() for c in letters[i : i + 512]]
        for g in cells:
            key.update(bytes.fromhex(g.digest))
        rows.append(optical(model.eye, cells))
    eye = torch.cat(rows)
    assert eye.shape == (len(letters), 384) and torch.isfinite(eye).all()
    projected = model.layer.encoder.optical(eye.to(model.device))
    assert projected.shape == (len(letters), D) and torch.isfinite(projected).all()
    return projected, dict(
        pictures=key.hexdigest(),
        optical=digest(eye.numpy()),
        projected=digest(projected.cpu().numpy()),
        shape=list(projected.shape),
    )


class Bank:
    def __init__(self, corpus, model, projected, seed):
        self.offsets, order, self.info = schedule(corpus.rows[:, 1], seed)
        dev = model.device
        self.model = model
        self.view = projected
        self.ids = torch.from_numpy(order).to(dev).long()
        self.cells = torch.from_numpy(corpus.cells).to(dev)
        self.rows = torch.from_numpy(corpus.rows).to(dev).long()
        self.at = torch.arange(width(LIMIT), device=dev)
        self.layout = layouts().to(dev)
        self.target = None
        if corpus.valid is not None:
            self.other = self.at[: int(corpus.rows[:, 4].max())]
            self.target = torch.as_tensor(index(*corpus.valid.T), device=dev, dtype=torch.long)

    def batch(self, n, lo, hi):
        row = self.rows[self.ids[lo:hi]]
        offset, sizes, _, where, count = row.unbind(1)
        sites = self.at[: n - 1]
        # Index padding back into this row, never into a neighbour.
        cells = self.cells[offset[:, None] + torch.minimum(sites, sizes[:, None] - 1)]
        projected = self.view[cells.long()].masked_fill((sites >= sizes[:, None])[..., None], 0)
        marks = self.layout[sizes, :n]
        label = None
        if self.target is not None:
            valid = self.other < count[:, None]
            label = self.target[where[:, None] + self.other * valid].masked_fill(~valid, -1)
        return (projected, marks, sizes), label


def rate(i, total):
    warm = ceil(0.04 * total)
    if i <= warm:
        return 0.02 * i / warm
    return 0.02 * (0.05 + 0.475 * (1 + cos(pi * (i - warm) / (total - warm))))


def step(model, features, prompt, opt, lr, target):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=prompt.is_cuda):
        values = score(model, prompt, *features)
    cost = marginal(values, target)
    loss = cost.mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([prompt], 1.0)
    opt.step()
    with torch.no_grad():
        answer = values.argmax(-1)
        correct = (target == answer[:, None]).any(-1)
        return torch.stack(
            (cost.detach().double().sum(), correct.sum().double(), norm.double(), loss.double())
        )


def fit(bank, start):
    net = bank.model.layer
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    prompt = torch.nn.Parameter(torch.zeros(D, device=bank.model.device))
    opt = torch.optim.AdamW([prompt], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    trace = []
    total = len(bank.offsets)
    begin = perf_counter()
    pending = []
    for i, args in enumerate(bank.offsets, 1):
        data, target = bank.batch(*args)
        v = step(net, data, prompt, opt, rate(i, total), target)
        pending.append(v)
        if i % 128 == 0 or i == total:
            q = torch.stack(pending).cpu().numpy()
            if not np.isfinite(q).all() or not torch.isfinite(prompt).all():
                raise ArithmeticError("Diverged")
            examples = args[-1] - bank.offsets[i - len(q)][1]
            stats = dict(
                first=i + 1 - len(q),
                last=i,
                examples=examples,
                loss=float(q[:, 0].sum()),
                exact=int(q[:, 1].sum()),
                norm=float(q[:, 2].max()),
                lr=rate(i, total),
                vector=float(prompt.detach().norm()),
            )
            trace.append(stats)
            print(
                "learn",
                i,
                total,
                round(stats["loss"] / examples, 4),
                round(stats["exact"] / examples, 4),
                round(stats["vector"], 3),
                round(perf_counter() - begin, 2),
                flush=True,
            )
            admission(start)
            pending = []
    assert sum(x["examples"] for x in trace) == bank.info["examples"] and i == total
    assert not any(p.grad is not None for p in net.parameters())
    return prompt.detach(), dict(chunks=trace, steps=total, seconds=perf_counter() - begin)


def cuda():
    bounds(20, True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)


def execute(pin):
    start = perf_counter()
    cuda()
    if FIT.exists() or MODEL.exists():
        raise FileExistsError("Keep the first query fit")
    bindings = binding(pin)
    c, letters = training()
    print("corpus", len(c.rows), len(c.cells), len(c.valid), flush=True)
    with job(0.78) as run:
        assert run.world == 1
        first = energy(run.gpus)
        model = reader(pin, run.device)
        bank, auth = physical(model, letters)
        training_bank = Bank(c, model, bank, SEED)
        print("ready", training_bank.info, round(perf_counter() - start, 2), flush=True)
        prompt, history = fit(training_bank, start)
        save_file(
            {
                "prompt": prompt.cpu().contiguous(),
                "reader": torch.tensor(list(bytes.fromhex(model.fit)), dtype=torch.uint8),
            },
            str(MODEL),
        )
        weight = sha(MODEL)
        clone = Query.load(model, MODEL, weight)
        assert torch.equal(prompt, clone.vector)
        assert binding(pin) == bindings
        receipt = dict(
            bindings=bindings,
            bank=auth,
            order=training_bank.info,
            history=history,
            reader=sum(p.numel() for m in (model.layer, model.eye) for p in m.parameters()),
            learned=prompt.numel(),
            weights=weight,
            bytes=MODEL.stat().st_size,
            before=first,
            after=energy(run.gpus),
            cost=admission(start),
        )
        assert receipt["reader"] == 16_377_335 and receipt["learned"] == 128
        write(FIT, receipt)
        print("terminal", sha(FIT), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
