"""Paired question training. No passage is shortened at the new group boundary."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import struct
import numpy as np
import torch

from equisymbol.phrase_reader import Field
from equisymbol.phrase_runs import WIDTH
from radial.stream_attention_transfer import SIDE
from research.reading_transfer import geometry, interaction, batches
from research.question_change import paths as d
from . import prepare as p, initialize as init

TRAVERSALS = 3
BATCH = 32
RUN_LIMIT = 12288
ORDER = 603194
TUNE = 3e-5
NEW = 3e-4
PAIR = 0.25
FIELDS = (
    "questions",
    "pairs",
    "located",
    "both",
    "assigned",
    "nll",
    "binding",
    "gradient",
    "alpha",
    "loss",
    "questions_long",
    "used",
)


@dataclass(frozen=True)
class Pack:
    ids: tuple
    pairs: int
    width: int
    tokens: int
    labels: int


def schedule(rows, pairs, lengths, epoch):
    """Bucket on both geometry and group count. Keep pairs atomic even in the tail."""
    v = rows["p"].astype(np.int64) + rows["q"]
    if not (
        len(rows) == len(lengths)
        and 2 <= min(v) <= max(v) <= 960
        and min(lengths) >= 6
        and max(lengths) <= WIDTH
        and min(rows["count"]) > 0
    ):
        raise ValueError("Bad course")
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or len(pairs)
        and (pairs.min() < 0 or pairs.max() >= len(rows))
    ):
        raise ValueError("Invalid pair address")
    linked = np.zeros(len(rows), bool)
    part = defaultdict(list)
    free = defaultdict(list)
    for a, b in pairs.tolist():
        if a == b or linked[a] or linked[b] or rows["p"][a] != rows["p"][b]:
            raise ValueError("Pair must be unique and about one passage")
        linked[[a, b]] = True
        key = ((max(int(lengths[a]), int(lengths[b])) + 63) // 64, (max(v[a], v[b]) + 127) // 128)
        part[key].append((a, b))
    for i in np.flatnonzero(~linked).tolist():
        free[((int(lengths[i]) + 63) // 64, (v[i] + 127) // 128)].append(i)
    rng = np.random.Generator(np.random.PCG64(ORDER + epoch))
    out = []
    for key in sorted(set(free) | set(part)):
        couples, singles = part[key], free[key]
        couple_order = rng.permutation(len(couples)).tolist()
        one_order = rng.permutation(len(singles)).tolist()
        tokens = min(WIDTH, 64 * int(key[0]))
        width = min(960, 128 * int(key[1]))
        cap = min(BATCH, (RUN_LIMIT // tokens) // 2 * 2)
        assert cap >= 2
        a = b = 0
        while a < len(couples) or b < len(singles):
            both = couple_order[a : a + cap // 2]
            alone = one_order[b : b + cap - 2 * len(both)]
            ids = tuple([k for z in both for k in couples[z]] + [singles[z] for z in alone])
            labels = max(int(rows["count"][j]) for j in ids)
            out.append(Pack(ids, len(both), width, tokens, labels))
            a += len(both)
            b += len(alone)
    all_ids = np.fromiter((j for entry in out for j in entry.ids), dtype=np.int64)
    assert np.array_equal(np.sort(all_ids), np.arange(len(rows))) and sum(e.pairs for e in out) == len(
        pairs
    )
    return [out[i] for i in rng.permutation(len(out))]


def signature(lst):
    final = sha256()
    for entry in lst:
        final.update(
            struct.pack("<5I", len(entry.ids), entry.pairs, entry.width, entry.tokens, entry.labels)
        )
        final.update(np.asarray(entry.ids, dtype="<u4").tobytes())
    return final.hexdigest()


class Course:
    def __init__(self, initial, device):
        receipt = d.read(init.OUT, initial)
        lesson = receipt["bindings"]["course"]
        sealed = p.verify(lesson)
        geo, rows, _, pairs = d.raw()
        info = sealed["projection"]
        assert info["cells"] == geo["cells"] and info["rows"] == len(rows) == d.COUNT
        for file, key in ((geometry.LAY, "layout"), (geometry.BANK, "bank")):
            d.check(file, geo[key])
        data = d.read(d.POPULATION, geo["bindings"]["population"])
        d.check(d.COURSE / "keys", data["private"]["keys"])
        lengths = np.load(p.PRIVATE / "lengths.npy", allow_pickle=False)
        assert len(lengths) == len(rows) and int(lengths.sum()) == info["positions"]
        order = [schedule(rows, pairs, lengths, i) for i in range(TRAVERSALS)]
        self.length = len(order[0])
        self.plan = [pack for visit in order for pack in visit]
        assert len(self.plan) == self.length * TRAVERSALS
        self.roster = dict(
            orders=[signature(v) for v in order],
            count=len(self.plan),
            glyphs=int(info["cells"]),
            runs=int(info["positions"]),
            questions=d.COUNT,
            pairs=d.PAIRS,
            above_512=info["above_512"],
        )
        print("course", self.roster, flush=True)
        self.device = device
        self.ink = batches.transfer(d.COURSE / "keys", "<i2", (-1,), device)
        self.layout = batches.transfer(geometry.LAY, "u1", (len(self.ink), SIDE), device)
        self.marks = batches.transfer(p.PRIVATE / "owners.bin", "<i2", (-1,), device)
        self.words = batches.transfer(p.PRIVATE / "words.bin", "<i2", (len(rows), WIDTH), device)
        self.gold = batches.transfer(d.COURSE / "sites", "<i4", (-1,), device)
        self.optics = torch.from_numpy(np.load(geometry.BANK, allow_pickle=False)).to(device)
        self.rows = torch.from_numpy(rows.view("<u4").reshape(-1, 6).astype(np.int64)).to(device)
        self.address = torch.arange(960, device=device)
        self.labels = torch.arange(int(rows["count"].max()), device=device)
        assert int(self.ink.min()) > 0 and len(self.ink) == len(self.marks) == info["cells"]
        assert not self.words.lt(0).any().item() and int(self.words.max()) < receipt["size"]

    def __getitem__(self, i):
        pack = self.plan[i]
        ids = torch.as_tensor(pack.ids, dtype=torch.long, device=self.device)
        r = self.rows.index_select(0, ids)
        _, start, q, v, first, count = r.unbind(1)
        j = self.address[None, : pack.width]
        live = j < (q + v)[:, None]
        at = (start[:, None] + j).masked_fill(~live, 0)
        marks = self.marks[at].masked_fill(~live, 0).long()
        words = self.words[:, : pack.tokens].index_select(0, ids).long()
        keys = self.ink[at].masked_fill(~live, 0).long()
        layout = self.layout[at].float().mul_(1.0 / 255)
        f = Field(words, marks, self.optics[keys], layout, r[:, 2:4].contiguous())
        k = self.labels[None, : pack.labels]
        empty = k >= count[:, None]
        gold = (
            self.gold[(k + first[:, None]).masked_fill(empty, 0)]
            .long()
            .masked_fill(~(k < count[:, None]), -1)
        )
        return f, gold, pack.pairs


def optimizer(net):
    groups = defaultdict(list)
    for name, t in net.named_parameters():
        trained = name.startswith(("layers.", "extra.", "sequence", "start.", "book."))
        decay = t.ndim >= 2 and not name.startswith(("book.", "sequence"))
        groups[trained, decay].append(t)
    return torch.optim.AdamW(
        [
            dict(params=pars, peak=TUNE if trained else NEW, weight_decay=0.01 if decay else 0.0)
            for (trained, decay), pars in groups.items()
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )


def rate(step, total):
    warm = math.ceil(0.05 * total)
    if step <= warm:
        return step / warm
    return 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (total - warm))


def weight(i, length):
    return max(0.0, 1.0 - i / length)


def train(net, opt, batch, step, total, alpha):
    f, gold, n = batch
    scale = rate(step, total)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * scale
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=gold.is_cuda):
        logits = net(f, alpha)
    nll, binding, delta = interaction.losses(logits, f.sizes, gold, n)
    loss = nll.mean() + PAIR * binding.sum() / max(1, n)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    torch._assert_async(
        torch.isfinite(loss) & torch.isfinite(norm), "Nonfinite gradient in visual reader"
    )
    opt.step()
    with torch.no_grad():
        local = logits.argmax(-1) - 96 * f.sizes[:, 0]
        hits = ((gold == local[:, None]) & (gold >= 0)).any(-1)
        both = hits[: 2 * n].reshape(n, 2).all(1).sum()
        constant = loss.new_tensor([len(hits), n, alpha])
        return (
            torch.stack(
                (
                    constant[0],
                    constant[1],
                    hits.sum(),
                    both,
                    (delta > 0).sum(),
                    nll.sum(),
                    binding.sum(),
                    norm,
                    constant[2],
                    loss,
                    ((f.words != 1).sum(-1) > 512).sum(),
                    (f.words != 1).sum(),
                )
            )
            .double()
            .detach()
        )


def totals(x, n):
    v = dict(zip(FIELDS, x.tolist(), strict=True))
    if not all(map(math.isfinite, v.values())) or not n:
        raise ValueError("Nonfinite reading loss")
    for k in ("gradient", "alpha", "loss"):
        v[k] /= n
    for k in ("questions", "pairs", "located", "both", "assigned", "questions_long", "used"):
        assert v[k] == int(v[k])
        v[k] = int(v[k])
    assert v["located"] <= v["questions"] and max(v["both"], v["assigned"]) <= v["pairs"]
    return v
