"""Compare future-picture objectives with a shared initial writer and schedule."""

import gc
import os
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save_file, load_file
import torch

from research.one_field import common as c
from research.stream_legend import sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from research import train_stream_glance as io
from . import sources as s
from .forecast import Future, Landmarks, ARMS, allocation, expectation

DATA = "fd098f4e86d21bf47c92502d36f82f629f5f30bbcde28c386aed9eefb8612479"
SEED = 617350
PASSES = 8
STEPS = 3372 * PASSES
TRIAL = s.PUBLIC / "trial.json"
DRAWS = 153458


def bind():
    a = s.verify(DATA)
    assert a["training"]["target_drawings"] == DRAWS
    return dict(
        data=DATA,
        source=a["bindings"],
        code={
            str(f): sha(f)
            for f in (
                s.CODE / "train.py",
                s.CODE / "forecast.py",
                "research/visual_support/train.py",
                "research/question_change/paths.py",
            )
        },
    )


def paths(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return s.PUBLIC / (arm + ".json"), s.HOME / arm


def init(device, arm):
    base = s.fit.restore("combined", s.ORIGINAL, s.TRIAL, device).requires_grad_(True).train()
    torch.manual_seed(SEED)
    actor = Future(base, arm).to(device)
    opt = torch.optim.AdamW(
        actor.parameters(), lr=0.0002, betas=(0.9, 0.98), weight_decay=0.03, fused=device.type == "cuda"
    )
    return actor, opt


class Training:
    def __init__(self, device, n):
        s.d.verify(s.fit.TRAIN)
        corpus = s.m.Course()
        self.material = s.m.Material(corpus, device)
        self.plan = s.fit.agenda(corpus, n)
        self.device = device
        with np.load(s.Y, allow_pickle=False) as z:
            self.index = Landmarks(
                *(
                    torch.as_tensor(z[label], dtype=torch.long, device=device)
                    for label in Landmarks._fields
                )
            )
        assert int((self.index.future >= 0).sum()) == DRAWS

    def get(self, j):
        p = self.plan[j]
        no = torch.as_tensor(p.ids, device=self.device)
        return self.material(p), Landmarks(*(v[no] for v in self.index))


def update(actor, opt, data, i, j):
    opt.param_groups[0]["lr"] = s.fit.rate(i, STEPS) * (2.0 / 7)
    opt.zero_grad(set_to_none=True)
    nll, err, count, ordered = actor(*data.get(j))
    objective = (nll + 2 * err) / data.plan[j].steps
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, foreach=True)
    opt.step()
    return torch.stack((nll.detach(), err.detach(), count.detach(), ordered.detach(), norm))


def known(device):
    a = torch.tensor([[0, 0, 1, -1], [-1, -1, -1, -1]], device=device)
    w = torch.tensor([[1, 0, -1], [-1, -1, -1]], device=device)
    logits = torch.tensor([0.0, 0.0, 0.0, 90.0], device=device).repeat(2, 3, 1).requires_grad_()
    p = allocation(logits, a)
    torch.testing.assert_close(p[0, 0], torch.tensor([2 / 3, 1 / 3, 0.0, 0.0], device=device))
    assert not p[1].any()
    expected = {"plan": 10 / 9, "bag": 1 / 9, "optical": 20 / 9}
    checks = {}
    embeddings = torch.tensor([1.0, -1.0, 0.0, 0.0], device=device).view(1, 4, 1).expand(2, -1, -1)
    for arm, ref in expected.items():
        loss, k, metric = expectation(arm, p, w, embeddings)
        assert (
            abs(float(loss.detach()) - ref) < 1e-6
            and k == 2
            and abs(float(metric.detach()) - 10 / 9) < 1e-6
        )
        (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
        assert not grad[1].any() and not grad[..., 3].any() and torch.isfinite(grad).all()
        checks[arm] = float(loss.detach())
    return checks


def probe(arm, data):
    net, opt = init(data.device, arm)
    signature = io.signature(net.net)
    hot = []
    for key in (
        lambda p: p.n,
        lambda p: p.n * p.t * len(p.ids),
        lambda p: p.t * p.k * len(p.ids),
        lambda p: p.n * p.n * len(p.ids),
        lambda p: len(p.ids),
    ):
        hot.append(max(range(len(data.plan)), key=lambda j: key(data.plan[j])))
    with torch.no_grad():
        # Evaluate the very same objective once through each implementation.
        f, ids = data.get(hot[0])
        p = data.plan[hot[0]]
        base = s.fit.loss(net.net, f, p.steps, True)
        new = net(f, ids)[0] / p.steps
        torch.testing.assert_close(base, new, atol=0, rtol=0)
    v = []
    for i, j in enumerate(hot + list(range(8)), 1):
        y = update(net, opt, data, i, j)
        assert torch.isfinite(y).all() and y[-1] > 0
        if i == 1:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        v.append(y.tolist())
    torch.cuda.synchronize()
    t = perf_counter()
    q = [
        update(net, opt, data, i, j)
        for i, j in enumerate(
            np.linspace(0, len(data.plan) - 1, 128, dtype=np.int32).tolist(), len(v) + 1
        )
    ]
    torch.cuda.synchronize()
    dt = perf_counter() - t
    z = torch.stack(q)
    assert torch.isfinite(z).all() and io.signature(net.net) != signature
    if arm != "rehearse":
        assert z[:, 1].sum() > 0 and z[:, 2].sum() > 0
    return dict(
        base=signature,
        initial_loss=float(base),
        activations=hot,
        early=v[:5],
        auxiliary_parameters=sum(p.numel() for p in net.parameters()) - s.m.ENTRIES,
        seconds=dt,
        updates=len(q),
        projected=1.5 * dt * STEPS / len(q),
        mean=z.mean(0).tolist(),
    )


def trial():
    root, t = c.setup([TRIAL], cpu=False)
    bindings = bind()
    with job(0.70) as run:
        assert run.world == 1
        start = energy(run.gpus)
        fixtures = known(run.device)
        data = Training(run.device, 1)
        per = {}
        for arm in ARMS:
            per[arm] = probe(arm, data)
            print(arm, per[arm]["projected"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        assert (
            len({v["base"] for v in per.values()}) == len({v["initial_loss"] for v in per.values()}) == 1
        )
        cost = measured(root, t, run, start)
        assert cost["allocated"] < 19 * (1 << 30)
        write(
            TRIAL,
            dict(
                bindings=bindings,
                fixtures=fixtures,
                probe=per,
                entries=s.m.ENTRIES,
                cost=cost,
                unit=os.environ["INVOCATION_ID"],
                admitted=max(v["projected"] for v in per.values()) < 4800,
            ),
        )
        print("trial", sha(TRIAL), flush=True)


def config(arm, pin):
    r = s.check.read(TRIAL, pin)
    if not r["admitted"] or set(r["probe"]) != set(ARMS) or r["bindings"] != bind():
        raise ValueError("Unverified trial")
    return dict(
        arm=arm,
        trial=pin,
        bindings=r["bindings"],
        seed=SEED,
        initial=r["probe"][arm]["base"],
        passes=PASSES,
        auxiliary=r["probe"][arm]["auxiliary_parameters"],
    )


def restore(arm, pin, trial_pin, device="cpu"):
    file, folder = paths(arm)
    row = s.check.read(file, pin)
    if row["job"] != config(arm, trial_pin) or row["step"] != STEPS or row["marks"] != 59966875 * PASSES:
        raise ValueError("Incomplete continuation")
    fn = folder / "weights.safetensors"
    s.check.check(fn, row["weights"])
    # No prediction-only map or feature metadata reaches inference.
    model = s.fit.Composer()
    model.load_state_dict(load_file(fn), strict=True)
    assert io.signature(model) == row["final"]
    return model.to(device).requires_grad_(False).eval()


def fit(arm, trial_pin, cursor=None):
    target, folder = paths(arm)
    if folder.exists() != bool(cursor) or cursor and sha(folder / "cursor.json") != cursor:
        raise FileExistsError("Use the verified interruption cursor")
    root, t = c.setup([target], cpu=False)
    meta = config(arm, trial_pin)
    with job(0.70) as run:
        assert run.world == 1
        begin = energy(run.gpus)
        data = Training(run.device, PASSES)
        net, opt = init(run.device, arm)
        assert io.signature(net.net) == meta["initial"]
        if cursor:
            state = io.resume(folder, net, opt, meta)
        else:
            folder.mkdir(mode=0o700)
            state = dict(step=0, runs=[], job=meta, history=[])
        event = dict(unit=os.environ["INVOCATION_ID"], first=state["step"] + 1, before=begin)
        state["runs"].append(event)
        logs = []
        for j in range(state["step"] + 1, STEPS + 1):
            logs.append(update(net, opt, data, j, j - 1))
            if j % 128 != 0 and j < STEPS:
                continue
            record = torch.stack(logs).cpu().double().numpy()
            assert np.isfinite(record).all()
            work = data.plan[j - len(logs) : j]
            total = sum(p.steps for p in work)
            nll, aux, count, distance, _ = record.sum(0).tolist()
            h = dict(
                first=state["step"] + 1,
                last=j,
                examples=sum(len(p.ids) for p in work),
                events=total,
                marks=sum(p.marks for p in work),
                nats=nll,
                auxiliary=aux,
                pictures=int(count),
                distance=distance,
                max_norm=float(record[:, -1].max()),
            )
            state["history"].append(h)
            state["step"] = j
            event["cost"] = c.device_cost(t, 5400)
            event["after"] = energy(run.gpus)
            assert sum(r["cost"]["wall_seconds"] for r in state["runs"]) < 5400
            print(
                arm,
                j,
                STEPS,
                round(nll / total, 5),
                round(aux / max(1, count), 5),
                round(event["cost"]["wall_seconds"], 3),
                flush=True,
            )
            logs = []
            if j % 1024 == 0 or j == STEPS:
                io.save(folder, net, opt, state)
                print("recovery", j, sha(folder / "cursor.json"), flush=True)
        totals = {
            k: sum(r[k] for r in state["history"]) for k in ("marks", "events", "examples", "pictures")
        }
        assert totals == {
            k: v * PASSES
            for k, v in dict(
                marks=59966875,
                events=1027331,
                examples=s.m.DRAWS,
                pictures=DRAWS if arm != "rehearse" else 0,
            ).items()
        }
        final = io.signature(net.net)
        assert final != meta["initial"] and all(torch.isfinite(p).all() for p in net.parameters())
        fn = folder / "weights.safetensors"
        if fn.exists():
            raise FileExistsError(fn)
        save_file(io.weights(net.net), fn)
        cost = measured(root, t, run, begin)
        assert cost["allocated"] < 19 * (1 << 30)
        write(
            target,
            dict(
                **state,
                **totals,
                updates=STEPS,
                weights=sha(fn),
                bytes=fn.stat().st_size,
                final=final,
                cursor=sha(folder / "cursor.json"),
                cost=cost,
            ),
        )
        restore(arm, sha(target), trial_pin)
        print("terminal", arm, sha(target), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    op, *values = sys.argv[1:]
    {"trial": trial, "fit": fit}[op](*values)
