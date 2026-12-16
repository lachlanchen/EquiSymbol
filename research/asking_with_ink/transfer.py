"""Blind development release and a separate address-only recount."""

from __future__ import annotations
from time import perf_counter
import sys
import numpy as np
import torch
from equisymbol.learned_query import Query, addresses, score
from research.stream_legend import write, sha
from . import train as t

MODES = ("query", "zero")
RAW = t.PRIVATE / "answers.npz"
FREEZE = t.PUBLIC / "intervals.json"
RESULT = t.PUBLIC / "titles.json"
SOURCE = "research/asking_with_ink/transfer.py"


def signed(pin):
    x = t.require(t.FIT, pin)
    if t.binding(x["bindings"]["shared"]) != x["bindings"] or sha(t.MODEL) != x["weights"]:
        raise ValueError("Source changed")
    assert sum(j["examples"] for j in x["history"]["chunks"]) == x["order"]["examples"] == 2651441
    return x


def file():
    q = t.INPUT / "dev.npz"
    p = t.source()[0]["parts"]["dev"]["sha256"]
    if sha(q) != p:
        raise ValueError("Changed source")
    return q, p


def corpus(labels=False):
    path, _ = file()
    with np.load(path, allow_pickle=False) as z:
        rows = z["row"]
        if not labels:
            # Neither the supervision address nor its multiplicity is needed.
            rows[:, 3:] = 0
        c = t.Corpus(z["cells"], rows, z["valid"] if labels else None)
    assert len(rows) == 102634
    t.check(c, len(t.source()[1]))
    return c


@torch.inference_mode()
def draw(bank, prompt):
    stream = []
    for n, b, e in bank.offsets:
        features, labels = bank.batch(n, b, e)
        if labels is not None:
            raise ValueError("Labels unavailable during inference")
        left, right = addresses(score(bank.model.layer, prompt, *features))
        stream.append(torch.stack((left, right), 1))
    out = torch.empty((len(bank.ids), 2), dtype=torch.long, device=bank.ids.device)
    out[bank.ids] = torch.cat(stream)
    return out.cpu().numpy().astype("<i4")


def validate(out, r):
    assert out.dtype == np.int32 and out.shape == (len(r), 2)
    a, b = out.T
    assert ((a >= 0) & (a < b) & (b <= r[:, 1]) & (b - a <= t.INTERVAL)).all()


def emit(pin):
    start = perf_counter()
    t.cuda()
    info = signed(pin)
    assert not FREEZE.exists() and not RAW.exists()
    c = corpus()
    answers = {}
    with t.job(0.78) as runner, torch.inference_mode():
        assert runner.world == 1
        before = t.energy(runner.gpus)
        model = t.reader(info["bindings"]["shared"], runner.device)
        projected, auth = t.physical(model, t.source()[1])
        assert auth == info["bank"]
        bank = t.Bank(c, model, projected, None)
        q = Query.load(model, t.MODEL, info["weights"])
        elapsed = {}
        for name, vector in zip(MODES, (q.vector, torch.zeros_like(q.vector)), strict=True):
            torch.cuda.synchronize()
            tick = perf_counter()
            answers[name] = draw(bank, vector)
            elapsed[name] = perf_counter() - tick
            validate(answers[name], c.rows)
        RAW.parent.mkdir(parents=True, exist_ok=True)
        np.savez(RAW, **answers)
        write(
            FREEZE,
            dict(
                fit=pin,
                source=file()[1],
                code=sha(SOURCE),
                order=bank.info,
                modes=MODES,
                files={RAW.name: sha(RAW)},
                seconds=elapsed,
                bank=auth,
                before=before,
                after=t.energy(runner.gpus),
                cost=t.admission(start),
            ),
        )
        print("terminal", sha(FREEZE), flush=True)


def joined(c, answers):
    groups = np.repeat(np.arange(len(c.rows)), c.rows[:, 4])
    first = c.valid[c.rows[:, 3]]
    single = first[:, 0] == first[:, 1]
    with_subject = c.rows[:, 1] != c.rows[:, 2]
    out = {}
    hits = {}
    for mode, pred in answers.items():
        validate(pred, c.rows)
        lo, hi = pred.T
        correct = (lo[groups] == c.valid[:, 0]) & (hi[groups] == c.valid[:, 1] + 1)
        bits = np.bincount(groups[correct], minlength=len(single))
        assert bits.max() <= 1
        # Alternative verification without flattened answer indices.
        y = np.zeros(len(single), bool)
        for i in range(int(c.rows[:, 4].max())):
            valid = c.rows[:, 4] > i
            a, b = c.valid[c.rows[valid, 3] + i].T
            y[valid] |= (lo[valid] == a) & (hi[valid] == b + 1)
        assert np.array_equal(y, bits)
        hits[mode] = y
    for name, mask in dict(
        all=np.ones(len(single), bool),
        single=single,
        long=~single,
        one_field=~with_subject,
        two_fields=with_subject,
    ).items():
        x, y = hits["query"][mask], hits["zero"][mask]
        n = len(x)
        out[name] = dict(
            n=n,
            query=int(x.sum()),
            zero=int(y.sum()),
            gains=int((x & ~y).sum()),
            losses=int((y & ~x).sum()),
            both=int((x & y).sum()),
        )
    a = out["all"]
    return out, a["query"] * 5 >= a["n"] * 4 and (a["query"] - a["zero"]) * 10 >= a["n"]


def grade(pin):
    start = perf_counter()
    root = t.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    p = t.require(FREEZE, pin)
    assert p["code"] == sha(SOURCE) and file()[1] == p["source"] and p["modes"] == list(MODES)
    assert signed(p["fit"])["bank"] == p["bank"] and sha(RAW) == p["files"][RAW.name]
    with np.load(RAW, allow_pickle=False) as z:
        assert set(z.files) == set(MODES)
        answers = {k: z[k] for k in MODES}
    c = corpus(True)
    summary, decision = joined(c, answers)
    cost = dict(
        seconds=perf_counter() - start,
        peak=int((root / "memory.peak").read_text()),
        swap=int((root / "memory.swap.peak").read_text()),
    )
    assert not cost["swap"] and cost["seconds"] < 2700
    print(summary, decision, flush=True)
    write(
        RESULT,
        dict(
            answers=pin,
            fit=p["fit"],
            source=p["source"],
            exact=summary,
            development_pass=decision,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    {"emit": emit, "grade": grade}[sys.argv[1]](*sys.argv[2:])
