"""Continue the same detector on two controlled layouts. Only the last step is retained."""

import math
import os
from pathlib import Path
from time import perf_counter
import sys

from safetensors.torch import load_file, save_file
import torch

from radial.stream_regions import Votes
from research import prepare_stream_neighbors as data
from research import reserve_stream_neighbors as material
from research.stream_runtime import job
from research.stream_legend import sha, write, read
from research.stream_neighbor_loss import objective
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

SCRIPT = "research/train_stream_neighbors.py"
CODE = (
    SCRIPT,
    "research/stream_neighbor_loss.py",
    "research/stream_runtime.py",
    "tests/test_stream_neighbors.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
)
HERE = data.src.HOME
PUBLIC = data.PUB
CHECK = PUBLIC / "preflight.json"
PRIOR = "fa0828eb86157de0716ed57b69d8f24d694dfa495eb4708381470f70d9958128"


def admit():
    c = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip("/")
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] in ("0", "1")
    assert (
        int((c / "memory.max").read_text()) <= 8 * 2**30
        and int((c / "memory.swap.max").read_text()) == 0
    )
    q, p = map(int, (c / "cpu.max").read_text().split())
    assert q <= 2 * p
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(data.SEED)


def bindings(pin):
    assert material.authenticate(PRIOR)["qualified"]
    data.verify(pin)
    return dict(
        plan=data.src.DESIGN,
        material=PRIOR,
        training=pin,
        source={k: sha(k) for k in CODE},
        parent=data.VOTES,
        release=data.CONFIG,
    )


def paths(arm):
    if arm not in data.ARMS:
        raise ValueError("unknown comparison")
    return PUBLIC / f"fit-{arm}.json", HERE / f"{arm}.safetensors"


def make(device):
    net = Votes()
    net.load_state_dict(load_file(str(data.PARENT)), strict=True)
    net = net.to(device, memory_format=torch.channels_last)
    trunk = list(net.local.parameters())
    external = [p for name, p in net.named_parameters() if not name.startswith("local.")]
    opt = torch.optim.AdamW(
        [dict(params=trunk), dict(params=external)],
        lr=0.0,
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    return net.train(), opt


def advance(net, opt, x, b, t):
    anneal = min(1, t / 128) * (0.53 + 0.47 * math.cos(math.pi * t / data.STEPS))
    opt.param_groups[0]["lr"] = 0.00014 * anneal
    opt.param_groups[1]["lr"] = 0.00036 * anneal
    opt.zero_grad(set_to_none=True)
    loss, terms = objective(net(1 - x[:, None].float() / 255.0), b)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    opt.step()
    return torch.cat((terms, loss.detach().reshape(1), norm.detach().reshape(1)))


def load_arm(mem, arm, n, device):
    xs = []
    for x in mem:
        # The common half is stored just once. Both arms take exactly the same
        # original examples in the same six positions of every minibatch.
        common = torch.from_numpy(x[:n, 0].copy()).to(device)
        varied = torch.from_numpy(x[:n, data.ORDERS.index(arm)].copy()).to(device)
        xs.append(torch.cat((common, varied), dim=1))
    return xs


def finite(totals):
    if not torch.isfinite(totals).all().item() or totals[4].item() != 0:
        raise ArithmeticError("nonfinite value or missing object")
    return totals.tolist()


def first_steps(mem, device):
    rows = {}
    for name in data.ARMS:
        net, opt = make(device)
        assert not opt.state
        images, labels = load_arm(mem, name, 16, device)
        initial = net.predict.weight.detach().clone()
        values = [
            finite(advance(net, opt, x, y, i))
            for i, (x, y) in enumerate(zip(images, labels, strict=True), 1)
        ]
        assert not torch.equal(initial, net.predict.weight)
        assert len(opt.state) == len(list(net.parameters()))
        rows[name] = values
        del net, opt, images, labels
    return rows


def train(mem, name, device, check, dst):
    model, opt = make(device)
    assert not opt.state
    images, labels = load_arm(mem, name, data.STEPS, device)
    torch.cuda.synchronize()
    start = perf_counter()
    record = []
    totals = torch.zeros((7,), device=device)
    for i, (x, b) in enumerate(zip(images, labels, strict=True), 1):
        vals = advance(model, opt, x, b, i)
        totals.add_(vals)
        if i <= 16:
            # Same kernels, seed, batch, and initial state as the disposable run.
            torch.testing.assert_close(
                vals, vals.new_tensor(check["steps"][name][i - 1]), atol=3e-5, rtol=3e-5
            )
        if i % 128 == 0:
            avg = finite(totals / 128)
            entry = dict(step=i, seconds=perf_counter() - start, mean=avg)
            print(name, i, round(avg[5], 5), round(entry["seconds"], 2), flush=True)
            record.append(entry)
            totals.zero_()
    assert len(record) * 128 == data.STEPS
    for prop in opt.state.values():
        assert prop["step"].item() == data.STEPS
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    assert all(torch.isfinite(x).all() for x in state.values())
    tmp = dst.with_suffix(".pending")
    save_file(state, str(tmp))
    probe = Votes()
    probe.load_state_dict(load_file(str(tmp)), strict=True)
    assert all(torch.equal(x, state[k]) for k, x in probe.state_dict().items())
    tmp.rename(dst)
    return dict(
        training=record,
        parameters=sum(x.numel() for x in model.parameters()),
        weights=sha(dst),
        bytes=dst.stat().st_size,
        steps=data.STEPS,
        samples=images.shape[0] * images.shape[1],
    )


def main(which, pin, admission=None):
    start = perf_counter()
    admit()
    dst = None
    if which == "check":
        out = CHECK
        assert admission is None
    else:
        out, dst = paths(which)
        assert not dst.exists()
    assert not out.exists()
    with job(0.36) as owner:
        initial = energy(owner.gpus)
        bind = bindings(pin)
        data_mem = data.slices()
        if which == "check":
            result = dict(steps=first_steps(data_mem, owner.device), discarded=True)
        else:
            assert sha(CHECK) == admission
            checking = read(CHECK)
            assert checking["bindings"] == bind and checking["discarded"]
            result = train(data_mem, which, owner.device, checking, dst)
        assert sha(data.OUT) == pin and sha(data.PARENT) == data.VOTES
        assert {k: sha(k) for k in CODE} == bind["source"]
        torch.cuda.synchronize()
        cost = resources(start)
        assert cost["reserved"] <= 10 * 2**30 and cost["swap"] == 0
        write(
            out,
            dict(
                arm=which,
                bindings=bind,
                admission=admission,
                measurements=cost,
                fields=[
                    "positive",
                    "negative",
                    "geometry",
                    "quality",
                    "missed",
                    "total",
                    "gradient_norm",
                ],
                board=[initial, energy(owner.gpus)],
                **result,
            ),
        )
        print(which, sha(out), cost, flush=True)


def check_models(training, admission, spaced, adjacent):
    expected = bindings(training)
    assert sha(CHECK) == admission and read(CHECK)["bindings"] == expected
    result = {}
    for name, pin in zip(data.ARMS, (spaced, adjacent), strict=True):
        p, src = paths(name)
        assert sha(p) == pin
        row = read(p)
        assert row["bindings"] == expected and row["arm"] == name and row["admission"] == admission
        assert (
            row["steps"] == data.STEPS
            and sha(src) == row["weights"]
            and row["samples"] == data.BATCH * data.STEPS
        )
        result[name] = dict(receipt=pin, weights=row["weights"])
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])
