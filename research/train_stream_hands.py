"""Continue the printed reader. Control and treatment have identical optimizer schedules."""

from __future__ import annotations
from hashlib import sha256
import sys
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from research import train_stream_reading_layer as prior
from research import observe_stream_hands as sight
from research.stream_hand_samples import Hand
from research.stream_legend import read, write, sha
from research.emit_stream_excerpts import bound

SOURCE = "research/train_stream_hands.py"
ARMS = ("print", "hands")
FOLDER = sight.source.HERE
LOCAL = sight.source.LOCAL


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Select print or hands")
    return FOLDER / (arm + "-fit.json"), LOCAL / (arm + ".safetensors")


def contract(pin):
    eyes = sight.checked(pin)
    release = read(sight.source.BASE)
    old, weights = prior.paths("field")
    initial = prior.check("field", release["fits"]["field"], release["observations"])
    assert eyes["source"] == sha(sight.source.CARD)
    assert release["decision"]["preference"] == "field"
    return initial, sight.binding() | {
        str(k): sha(k)
        for k in (
            SOURCE,
            "research/stream_hand_samples.py",
            sight.OUT,
            old,
            prior.PUBLIC / "order.json",
            "radial/stream_reading_layer.py",
        )
    }


def sealed(arm, key):
    out, path = paths(arm)
    if not __debug__ or sha(out) != key:
        raise ValueError("A fitted layer is required")
    item = read(out)
    initial, bindings = contract(item["observations"])
    assert item["weights"] == sha(path) and item["bindings"] == bindings and item["arm"] == arm
    assert item["parent"] == initial["weights"] and item["parameters"] == initial["parameters"]
    assert item["draws"] == initial["draws"] and item["steps"] == initial["steps"]
    assert item["supervised"] == initial["supervised"] and not item["cost"]["swap"]
    assert (arm == "print") == (item["ink"] is None)
    return item


def train(arm, pin):
    clock = perf_counter()
    out, path = paths(arm)
    temp = path.with_suffix(".partial")
    if any(x.exists() for x in (out, path, temp)):
        raise FileExistsError("Use the stored checkpoint")
    original, fixed = contract(pin)
    coverage = prior.verify(original["observations"])
    assert not original["cost"]["swap"]
    policy = prior.verify_schedule(prior.SCHEDULE)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with prior.job(0.76) as run:
        assert (
            run.world == 1 and "4090" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
        )
        device = run.device
        torch.manual_seed(prior.SEED)
        net = prior.Layer(prior.N, "field")
        start = load_file(str(prior.paths("field")[1]))
        net.load_state_dict(start, strict=True)
        assert net.sizes() == original["parameters"]
        net.train().to(device)
        schedule = prior.Sequence(device)
        data, styles, keys, target = prior.inputs("field", device)
        assert target is None
        replace = Hand(device) if arm == "hands" else None
        total = len(schedule.plan)
        assert total == original["steps"] == 30081
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.00025, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        sums = torch.zeros(5, dtype=torch.float64, device=device)
        draws = torch.zeros(4, dtype=torch.long, device=device)
        history = []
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
            loss, series, trace = prior.loss_on_batch(net, batch, keys, None)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            draws.add_(trace)
            sums[:4] += series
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
                    max_norm=peak,
                    seconds=wall,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                )
                history.append(info)
                print("step", i, round(nats / n, 6), int(hits), int(n), round(wall, 2), flush=True)
                assert info["peak_allocated"] <= 19 * 2**30
                sums.zero_()
        elapsed = perf_counter() - first
        assert draws.tolist() == original["draws"] and digest.hexdigest() == policy["passage"]["order"]
        assert supervised == original["supervised"] == policy["supervised"]
        ink = replace.report() if replace else None
        state = net.deployed()
        updated = {k: int((v != start[k]).sum()) for k, v in state.items()}
        assert all(v.isfinite().all() for v in state.values()) and sum(updated.values()) > 0
        save_file(state, str(temp))
        cached = load_file(str(temp))
        restored = prior.Layer(prior.N, "field")
        restored.load_state_dict(cached, strict=True)
        assert all(torch.equal(restored.state_dict()[k], v) for k, v in state.items())
        assert contract(pin) == (original, fixed) and prior.verify(original["observations"]) == coverage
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
            cost=bound(clock),
        )
        temp.rename(path)
        write(out, item)
        print("terminal", arm, sha(out), item["weights"], item["cost"], flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
