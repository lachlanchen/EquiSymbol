"""Train one character projection on paired physical observations and a full legal softmax."""

from hashlib import sha256
from time import perf_counter
from contextlib import nullcontext
import math
import sys

import torch
from safetensors.torch import load_file, save_file

from radial.stream_reading_layer import MODES, Layer, FEATURES, HIDDEN, CENTRAL
from research.stream_reading_batches import SEED, Sequence, trace, rate, verify_schedule, N, ALONE
from research.stream_reading_loss import objective, probe
from research.observe_stream_reading_layer import verify, FEATURES_DIR, LOCAL, PUBLIC
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import sha, read, write

SCHEDULE = "2a045f5c500728c8c9dd2f9f30c866341a05178604cd6e3a2789bdec81b01cea"
HERE = "research/train_stream_reading_layer.py"


def paths(mode):
    if mode not in MODES:
        raise ValueError("Unknown output family")
    return PUBLIC / (mode + "-fit.json"), LOCAL / (mode + ".safetensors")


def dependencies():
    return {
        f: sha(f)
        for f in (
            HERE,
            "research/stream_reading_loss.py",
            "research/stream_reading_batches.py",
            "research/observe_stream_reading_layer.py",
            "research/stream_runtime.py",
            "research/stream_foreign_features.py",
            "radial/stream_reading_layer.py",
        )
    }


def inputs(mode, device):
    def table(name):
        return load_file(str(FEATURES_DIR / (name + ".safetensors")), device=str(device))

    data = table("fit")
    anchor = table("reference")["keys"].float()
    mentor = table("vision")["visual"] if mode == "mentor" else None
    return data["frozen"], data["style"], anchor, mentor


def loss_on_batch(net, batch, keys, visual, fast=True):
    pieces, valid, alone, target, fingerprint = batch
    with torch.autocast("cuda", torch.bfloat16) if pieces.is_cuda else nullcontext():
        other = net.contextual(alone)
        h = torch.cat((net.contextual(pieces, valid).reshape(-1, HIDDEN), other.reshape(-1, HIDDEN)))
        central = torch.cat(
            (pieces[..., :CENTRAL].reshape(-1, CENTRAL), alone[..., :CENTRAL].reshape(-1, CENTRAL))
        )
        loss, summary = objective(net, h, central, keys, target, visual, fused=fast)
    return loss, summary, fingerprint


def check(mode, stamp, feature_pin):
    path, weights = paths(mode)
    if not stamp or sha(path) != stamp:
        raise ValueError("Terminal fit required")
    answer = read(path)
    ref = verify_schedule(SCHEDULE)
    assert answer["passage"] == ref["passage"] and answer["observations"] == feature_pin
    assert answer["bindings"] == dependencies() and answer["weights"] == sha(weights)
    assert answer["steps"] == ref["passage"]["steps"] and answer["supervised"] == ref["supervised"]
    assert answer["mode"] == mode and not answer["cost"]["swap"]
    return answer


def main(mode, feature_pin, schedule_pin):
    start = perf_counter()
    out, path = paths(mode)
    if out.exists() or path.exists() or schedule_pin != SCHEDULE:
        raise ValueError("Existing fit or unknown schedule")
    policy = verify_schedule(schedule_pin)
    records = verify(feature_pin)
    inputs_sha = dependencies()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    meta = policy["passage"]
    with job(0.78) as run:
        if (
            run.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("Single 4090 required")
        dev = run.device
        torch.manual_seed(715418)
        fixture = probe(dev)
        print("fixture", fixture, flush=True)
        torch.manual_seed(SEED)
        net = Layer(N, mode, training_projection=True)
        before = {key: x.detach().clone() for key, x in net.named_parameters()}
        size = net.sizes()
        net = net.train().to(dev)
        seq = Sequence(dev)
        obs, styles, bank, target = inputs(mode, dev)
        assert obs.shape[2] == FEATURES and bank.shape == (N, CENTRAL)
        assert target is None or target.shape == (N, CENTRAL)
        assert len(seq.plan) == meta["steps"]
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        print("start", mode, len(seq.plan), size, round(perf_counter() - start, 2), flush=True)
        sums = torch.zeros(5, device=dev, dtype=torch.float64)
        marks = torch.zeros(4, device=dev, dtype=torch.int64)
        digest = sha256()
        pixels = 0
        progress = []
        total = len(seq.plan)
        trained = 0
        start_pass = perf_counter()
        for i, (w, ids) in enumerate(seq.plan, 1):
            trace(digest, w, ids)
            lr = rate(i, total)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            batch = seq.batch(w, ids, obs, styles)
            loss, summary, stamp = loss_on_batch(net, batch, bank, target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            marks.add_(stamp)
            sums[:4] += summary
            sums[4] = torch.maximum(sums[4], norm.double())
            pixels += len(ids) * w + ALONE
            if i % 512 == 0 or i in (1, 16, 64, 128, total):
                values = sums.tolist()
                assert all(math.isfinite(k) for k in values)
                n = int(values[3])
                trained += n
                now = perf_counter()
                line = dict(
                    step=i,
                    rate=lr,
                    targets=n,
                    nats=values[0] / n,
                    auxiliary=values[1] / n,
                    correct=int(values[2]),
                    max_grad=values[4],
                    seconds=now - start,
                    allocated=torch.cuda.max_memory_allocated(),
                )
                progress.append(line)
                print(
                    "step",
                    i,
                    "of",
                    total,
                    "nats",
                    round(line["nats"], 5),
                    "aux",
                    round(line["auxiliary"], 5),
                    "acc",
                    round(values[2] / n, 6),
                    "train/s",
                    int(trained / (now - start_pass)),
                    "seconds",
                    round(now - start, 3),
                    "peak",
                    line["allocated"],
                    flush=True,
                )
                if line["allocated"] > 21 * 2**30 or now - start > 10800:
                    raise RuntimeError("Bounded resources exceeded")
                sums.zero_()
        elapsed = perf_counter() - start_pass
        assert digest.hexdigest() == meta["order"] and trained == policy["supervised"]
        assert pixels == meta["padded"] + meta["extra"]
        state = net.deployed()
        changes = {k: int(v.detach().cpu().ne(before[k]).sum()) for k, v in net.named_parameters()}
        assert all(v.isfinite().all() for v in state.values()) and sum(changes.values()) > 0
        temp = path.with_suffix(".partial")
        save_file(state, str(temp))
        check_state = load_file(str(temp))
        restored = Layer(N, mode)
        restored.load_state_dict(check_state, strict=True)
        assert all(torch.equal(k, state[n]) for n, k in restored.state_dict().items())
        assert (
            inputs_sha == dependencies()
            and verify(feature_pin) == records
            and verify_schedule(schedule_pin) == policy
        )
        cost = resources(start)
        if (
            cost["wall_seconds"] > 10800
            or cost["allocated"] > 21 * 2**30
            or cost["cgroup_peak"] > 20 * 2**30
            or cost["swap"]
        ):
            raise RuntimeError("Fit outside limits")
        result = dict(
            mode=mode,
            observations=feature_pin,
            order=schedule_pin,
            bindings=inputs_sha,
            file=str(path),
            weights=sha(temp),
            bytes=temp.stat().st_size,
            parameters=size,
            changed=changes,
            probe=fixture,
            seed=SEED,
            passage=meta,
            steps=i,
            padded=pixels,
            supervised=trained,
            pass_seconds=elapsed,
            draws=marks.tolist(),
            framework=torch.__version__,
            cost=cost,
            history=progress,
        )
        temp.rename(path)
        write(out, result)
        print("sealed", mode, sha(out), result["weights"], result["draws"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
