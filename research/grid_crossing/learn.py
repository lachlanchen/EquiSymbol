"""Change only the practice addresses and the extension layer of Hands."""

import numpy as np
import torch
from safetensors.torch import load
from equisymbol import visual_grid as g, third_coordinate as cr
from research.writing_hands import learn as before, study as parent, ink
from research.paired_type import learning as f
from . import study as s
from .study import c

PERIOD = before.PERIOD
TOTAL = before.TOTAL
B = before.B
rate = before.rate
EPOCHS = parent.EPOCHS
WIDTH = f.m.LENGTH
PAD = 5
CHANGE = 10296


def bindings(pin):
    return [
        *before.bindings(s.INK),
        s.R / "reserve.py",
        s.R / "learn.py",
        s.R / "preflight.py",
        c.check(s.path("source"), pin),
        c.check(parent.path("hands"), s.HANDS),
        parent.R / "study.py",
        "equisymbol/third_coordinate.py",
        "tests/test_third_coordinate.py",
        "tests/test_grid_crossing.py",
    ]


def practice(desc):
    if desc.shape != (247099, 5) or not (
        0 < desc[:, 1].min() and desc[:, 1].max() < g.SIZE
    ):
        raise ValueError("Expected the complete letter roster")
    assert CHANGE * WIDTH - len(desc) == PAD
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    choices = []
    for _ in range(EPOCHS):
        p = rng.permutation(len(desc)).astype("<i4")
        choices.append(np.concatenate([p, p[:PAD]]))
    index = np.stack(choices).reshape(EPOCHS, CHANGE, WIDTH)
    label = desc[index, 1].astype("<i4")
    return index + g.SIZE, label


def replace(y, ids, extra):
    """Only rewrite the composition half, never the shared replay labels."""
    where = ids < CHANGE
    if where.any():
        y[B // 2 + np.flatnonzero(where), 1 : WIDTH + 1] = extra[ids[where]]
    return y


class Course(before.Course):
    def __init__(self, arm):
        if arm not in s.ARMS:
            raise ValueError(arm)
        super().__init__(s.INK)
        self.cover = arm != "repeat"
        material = parent.read("ink", s.INK)
        desc = np.load(parent.file(material, ink.TRACE), allow_pickle=False)
        self.info = {}
        if self.cover:
            addresses, self.new = practice(desc)
            self.styled[:, :CHANGE] = torch.from_numpy(addresses).cuda()
            self.extra = torch.from_numpy(self.new).long().cuda()
            self.info = dict(
                permutation=c.digest(addresses.tobytes()),
                labels=c.digest(self.new.tobytes()),
                coverage=CHANGE,
                changed_marks=int(addresses.size),
                pad=PAD * EPOCHS,
            )
        # Check every surviving and replacement practice label separately.
        old = self.plain.cpu().numpy()
        mapping = np.concatenate([np.arange(g.SIZE, dtype="i4"), desc[:, 1]])
        counts = np.zeros(len(mapping), dtype="<i8")
        for p in range(EPOCHS):
            ix = self.styled[p].cpu().numpy()
            observed = mapping[ix]
            if self.cover:
                assert np.array_equal(observed[:CHANGE], self.new[p])
                assert np.array_equal(observed[CHANGE:], old[CHANGE:])
                assert (
                    np.bincount(ix[:CHANGE].ravel(), minlength=len(mapping))[
                        g.SIZE :
                    ].min()
                    == 1
                )
            else:
                assert np.array_equal(observed, old)
            counts += np.bincount(ix.ravel(), minlength=len(mapping))
        n = counts[g.SIZE :]
        assert np.count_nonzero(n) == (
            len(desc) if self.cover else material["used_variants"]
        )
        assert counts.sum() == EPOCHS * WIDTH * f.m.N
        self.info.update(
            all_presentations=int(counts.sum()),
            plain=int(counts[: g.SIZE].sum()),
            variants=int(n.sum()),
            unique_drawings=int(np.count_nonzero(n)),
            unique_codes=int(len(np.unique(desc[n > 0, 1]))),
            by_origin={
                v: int(n[desc[:, 3] == i].sum())
                for i, v in enumerate(ink.CATEGORIES)
                if i
            },
            count_sha=c.digest(counts.tobytes()),
        )

    def batch(self, i):
        if not self.cover:
            return super().batch(i)
        j = i - 1
        p = j // PERIOD
        ids = self.sequence[j]
        replay = self.x[ids[:48]]
        line = ids[48:] - f.m.N
        plain = torch.where(
            (line < CHANGE)[:, None],
            self.extra[p, line.clamp_max(CHANGE - 1)],
            self.plain[line],
        )
        both = before.compose(plain, self.styled[p, line], self.atlas, i)
        labels = replace(self.y[self.order[j]], self.order[j, 48:] - f.m.N, self.new[p])
        return (replay, *both, labels)


def start(arm):
    doc = parent.read("hands", s.HANDS)
    assert doc["steps"] == TOTAL
    payload = parent.file(doc, "hands.safetensors").read_bytes()
    net = cr.Eye(arm)
    missing, extra = net.load_state_dict(load(payload), strict=False)
    expect = (
        ["refine.contrast.bias", "refine.contrast.weight"]
        if arm in ("cross", "row")
        else []
    )
    assert not extra and sorted(missing) == expect
    if not expect:
        assert f.old.code(net) == doc["state"]
    else:
        assert all(
            not t.detach().count_nonzero() for t in net.refine.contrast.parameters()
        )
    return net.to(device="cuda", memory_format=torch.channels_last)


class Learn(before.Learn):
    def __init__(self, arm):
        f.initialize()
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.cuda.matmul.allow_tf32
        self.net = start(arm).train()
        self.initial = f.old.code(self.net)
        self.params = list(self.net.parameters())
        self.temporary = 0
        self.opt = torch.optim.AdamW(
            self.params, lr=rate(1), weight_decay=0.01, fused=True
        )
        self.arm = arm


def restore(arm, raw, model, x):
    fresh = cr.Eye(arm)
    fresh.load_state_dict(load(raw), strict=True)
    assert f.old.code(fresh) == f.old.code(model)
    assert all(torch.isfinite(t).all() for t in fresh.state_dict().values())
    fresh.to(device="cuda", memory_format=torch.channels_last).eval()
    with torch.inference_mode():
        v, a = model.eval()(x)
        w, b = fresh(x)
        assert torch.equal(a, b)
        return float((v - w).abs().max())
