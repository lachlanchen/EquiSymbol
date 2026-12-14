"""Continue the shared printed reader with simultaneous stroke observations."""

from __future__ import annotations
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from research import observe_stream_joined_ink as obs
from research.stream_legend import read, write, sha
from research.stream_joined_ink_loss import batch_loss, probe
from radial.stream_joined_ink import Fusion
from research.train_stream_corpus import energy

old = obs.prior
prior = old.prior
SOURCE = "research/train_stream_joined_ink.py"


def paths(arm):
    if arm not in obs.ARMS:
        raise ValueError("A registered encoder is required")
    return obs.PUBLIC / ("fit-" + arm + ".json"), obs.LOCAL / (arm + ".safetensors")


def contract(pin, arm):
    tape = obs.checked(pin, arm)
    start, _ = old.contract(tape["bindings"]["observations"])
    control = old.sealed("hands", obs.BASE)
    assert control["parent"] == start["weights"]
    return (
        start,
        control,
        dict(
            observation=pin,
            tape=tape["measurements"][arm],
            control=obs.BASE,
            script=sha(SOURCE),
            source={
                p: sha(p)
                for p in (
                    "research/stream_joined_ink_loss.py",
                    "radial/stream_joined_ink.py",
                    "research/train_stream_corpus.py",
                )
            },
        ),
    )


def sealed(arm, key):
    out, path = paths(arm)
    if not __debug__ or not key or sha(out) != key:
        raise ValueError("Check the terminal state digest")
    item = read(out)
    printed, r, f = contract(item["observations"], arm)
    assert item["arm"] == arm and item["bindings"] == f and item["weights"] == sha(path)
    assert item["parent"] == printed["weights"]
    for name in ("order", "supervised", "steps", "draws", "ink"):
        assert item[name] == r[name]
    assert item["parameters"] == Fusion(prior.N).sizes() and not item["cost"]["swap"]
    return item


def augment(arm, device):
    data, styles, keys, _ = prior.inputs("field", device)
    extra = load_file(str(obs.FILES / (arm + ".safetensors")), device=str(device))
    with torch.no_grad():
        eye = obs.ink.reader(arm, device)
        sizes = eye.sizes()
        bank = torch.cat((keys, eye.directions()), -1)
        assert torch.isfinite(bank).all()
    labels = np.fromfile(old.sight.source.FOLDER / "rows.bin", old.sight.source.RECORD)["label"].astype(
        "i8"
    )
    rank = torch.from_numpy(np.argsort(labels, kind="stable")).to(device)
    hand = old.Hand(device)
    assert torch.isfinite(extra["hand"]).all() and torch.isfinite(extra["printed"]).all()
    assert data.ne(0).any(-1).all()
    hand.vector = torch.cat((hand.vector, extra["hand"].index_select(0, rank)), -1)
    return torch.cat((data, extra["printed"]), -1), styles, bank, hand, sizes


@torch.no_grad()
def initial(net, data, bank, start):
    old_net = prior.Layer(prior.N, "field")
    old_net.load_state_dict(start, strict=True)
    old_net.to(data.device)
    x = data[0, :64].view(4, 16, -1).float().clone()
    x[..., 384:] = torch.randn_like(x[..., 384:])
    ref = old_net(x[..., :384], bank[:, :128])
    y = net(x, bank)
    assert torch.equal(y.argmax(-1), ref.argmax(-1))
    err = float((ref - y).abs().max())
    assert err < 1e-4
    return dict(positions=64, max_error=err)


def train(arm, pin):
    clock = perf_counter()
    out, path = paths(arm)
    temp = path.with_suffix(".partial")
    if any(x.exists() for x in (out, path, temp)):
        raise FileExistsError("Use the stored checkpoint")
    original, reference, fixed = contract(pin, arm)
    coverage = prior.verify(original["observations"])
    assert not original["cost"]["swap"]
    policy = prior.verify_schedule(prior.SCHEDULE)
    obs.policy()
    with prior.job(0.76) as run:
        assert (
            run.world == 1 and "4090" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
        )
        device = run.device
        tested = probe(device)
        torch.manual_seed(prior.SEED)
        net = Fusion(prior.N)
        start = load_file(str(prior.paths("field")[1]))
        net.attach(start)
        assert net.sizes()["served"] == original["parameters"]["served"] + 163 * 192 + 193 * 2
        net.train().to(device)
        schedule = prior.Sequence(device)
        data, styles, keys, replace, sizes = augment(arm, device)
        init = initial(net, data, keys, start)
        total = len(schedule.plan)
        assert total == original["steps"] == 30081
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.00025, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        sums = torch.zeros(5, dtype=torch.float64, device=device)
        draws = torch.zeros(4, dtype=torch.long, device=device)
        gates = torch.zeros(6, dtype=torch.float64, device=device)
        history = []
        e0 = energy(run.gpus)
        digest = sha256()
        supervised = 0
        first = perf_counter()
        print("restored", arm, total, round(first - clock, 2), flush=True)
        for i, (w, ids) in enumerate(schedule.plan, 1):
            prior.trace(digest, w, ids)
            lr = prior.rate(i, total) / 4.0
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            batch = schedule.batch(w, ids, data, styles)
            if replace is not None:
                batch = replace.mix(batch, i in (1, 34, total))
            loss, series, trace = batch_loss(net, batch, keys)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            draws.add_(trace)
            sums[0] += series[0]
            sums[2:4] += series[1:3]
            gates += series[3:]
            sums[4] = torch.maximum(sums[4], norm.double())
            if i % 1024 == 0 or i in (1, 16, 128, 512, total):
                assert sums.isfinite().all()
                nats, _, hits, n, peak = sums.tolist()
                supervised += int(n)
                wall = perf_counter() - first
                info = dict(
                    step=i,
                    rate=lr,
                    nats=nats / n,
                    hits=int(hits),
                    positions=int(n),
                    coefficients=(gates / n).tolist(),
                    max_norm=peak,
                    seconds=wall,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                )
                history.append(info)
                print("step", i, round(nats / n, 6), int(hits), int(n), round(wall, 2), flush=True)
                assert info["peak_allocated"] <= 19 * 2**30
                sums.zero_()
                gates.zero_()
        e1 = energy(run.gpus)
        elapsed = perf_counter() - first
        assert draws.tolist() == original["draws"] and digest.hexdigest() == policy["passage"]["order"]
        assert supervised == original["supervised"] == policy["supervised"]
        ink = replace.report()
        assert ink == reference["ink"] and digest.hexdigest() == reference["order"]
        state = net.deployed()
        updated = {k: int((v != start.get(k, 0)).sum()) for k, v in state.items()}
        assert all(v.isfinite().all() for v in state.values()) and sum(updated.values()) > 0
        save_file(state, str(temp))
        cached = load_file(str(temp))
        restored = Fusion(prior.N)
        restored.load_state_dict(cached, strict=True)
        assert all(torch.equal(restored.state_dict()[k], v) for k, v in state.items())
        assert (
            contract(pin, arm) == (original, reference, fixed)
            and prior.verify(original["observations"]) == coverage
        )
        item = dict(
            arm=arm,
            observations=pin,
            parent=original["weights"],
            bindings=fixed,
            parameters=net.sizes(),
            weights=sha(temp),
            file=str(path),
            bytes=temp.stat().st_size,
            changed=updated,
            steps=total,
            order=digest.hexdigest(),
            supervised=supervised,
            draws=draws.tolist(),
            pass_seconds=elapsed,
            history=history,
            framework=torch.__version__,
            ink=ink,
            cost=obs.costs(clock),
            alignment=init,
            probe=tested,
            sensor=sizes,
            energy_before=e0,
            energy_after=e1,
            levels=["print", "stroke", "print_negative", "stroke_negative", "print_zero", "stroke_zero"],
        )
        temp.rename(path)
        write(out, item)
        print("terminal", arm, sha(out), item["weights"], item["cost"], flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
