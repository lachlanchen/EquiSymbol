"""Fit on exactly the archived pictures. Rebuild the live matrix on every optimizer step."""

from __future__ import annotations
import math
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from radial.stream_frequency_code import FrequencyCode
from research import reserve_stream_frequency_code as source
from research.train_stream_impressions import batches, rate, checksum, STEPS, SKIP, DIRECTORY
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy

CONTROL = source.base
ARMS = ("shared", "random", "frequent")
MARK = "research/train_stream_frequency_code.py"
CHECK = source.PUB / "admission.json"
FILES = (MARK, "radial/stream_frequency_code.py", "tests/test_stream_frequency_code.py")
FEED = "04c536874894d9f3165035bf35e0be40f1ba25841f6bd4bb6388a585676b070c"


def bind(pin, verify):
    if pin != FEED:
        raise ValueError("Unexpected panel")
    data = source.signed(pin)
    base = CONTROL.archive(source.CACHE, verify)
    assert set(data["assigned"]) == set(ARMS)
    assert data["training"] == base["archive"]["hidden"] + base["archive"]["visible"]
    return (
        dict(roster=pin, cache=source.CACHE, program={f: sha(f) for f in FILES}),
        data["assigned"],
        base,
    )


def paths(mode):
    if mode not in ARMS:
        raise ValueError("Unrecognized assignment")
    return source.DIR / (mode + ".safetensors"), source.PUB / (mode + ".json")


def build(mode, device, by_mode):
    torch.manual_seed(8122826)
    model = FrequencyCode(by_mode[mode]).to(device)
    # Vectors (including normalization gains and offsets) have no weight penalty.
    groups = [
        dict(
            params=[v for v in model.parameters() if (v.ndim > 1) == wd],
            weight_decay=0.01 if wd else 0.0,
        )
        for wd in [True, False]
    ]
    opt = torch.optim.AdamW(groups, lr=rate(1), betas=(0.9, 0.95), fused=device.type == "cuda")
    return model, opt


def optimize(directory, mode, device, by_mode, *, disposable):
    begin = perf_counter()
    model, opt = build(mode, device, by_mode)
    n = 16 if disposable else STEPS
    initial = checksum(model)
    trunk = checksum(model.features)
    history = []
    interval = 0
    tx = perf_counter()
    for i, (x, y) in enumerate(batches(directory, device, n), 1):
        for group in opt.param_groups:
            group["lr"] = rate(i)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores = model.compiled(x)
            loss = F.cross_entropy(scores, y, ignore_index=SKIP)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            stats = torch.stack(
                ((y != SKIP).sum(), (scores.argmax(1) == y).sum(), loss.detach(), norm.float())
            )
            interval = interval + stats.double()
        del scores, loss
        if i == n or i % 128 == 0:
            samples, correct, cost, norm = interval.tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = perf_counter()
            k = 16 if disposable else 128
            if samples <= 0 or not (math.isfinite(cost) and math.isfinite(norm)):
                raise FloatingPointError("Nonfinite training record")
            history.append(
                dict(
                    step=i,
                    lr=rate(i),
                    sites=int(samples),
                    top1=int(correct),
                    mean_nats=cost / k,
                    mean_norm=norm / k,
                    seconds=end - tx,
                )
            )
            if i % 1024 == 0 or i == n:
                print(
                    mode,
                    "disposable" if disposable else "fit",
                    i,
                    round(cost / k, 5),
                    round(correct / samples, 5),
                    round(end - begin, 2),
                    flush=True,
                )
            tx = perf_counter()
            interval = 0
    final = checksum(model)
    assert initial != final and trunk != checksum(model.features)
    assert len(opt.state) == len(list(model.parameters()))
    assert {int(v["step"]) for v in opt.state.values()} == {n}
    for v in opt.state.values():
        assert torch.isfinite(v["exp_avg"]).all() and torch.isfinite(v["exp_avg_sq"]).all()
    for p in model.parameters():
        assert torch.isfinite(p).all()
    result = dict(
        arm=mode,
        discarded=disposable,
        steps=n,
        initial=initial,
        features=trunk,
        terminal=final,
        parameters=model.sizes(),
        sites=sum(x["sites"] for x in history),
        curve=history,
        torch=str(torch.__version__),
        seconds=perf_counter() - begin,
    )
    return (None if disposable else model), result


@torch.inference_mode()
def compare(model, x):
    """Diagnostic of two different evaluation orders at the same weights."""
    z = model.features_of(x)
    a = model.multiply(z)
    b = model.combine(model.components(z))
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(
        rows=len(z), differences=int((a.argmax(1) != b.argmax(1)).sum()), peak=float((a - b).abs().max())
    )


def preflight(owner, pin):
    start = perf_counter()
    assert owner.gpus == (0,) and not CHECK.exists()
    before = energy(owner.gpus)
    bc, table, base = bind(pin, True)
    x, _ = next(batches(DIRECTORY, owner.device, 1))
    tests = {}
    for mode in ARMS:
        head, _ = build(mode, owner.device, table)
        initial = compare(head, x[:160])
        del head, _
        net, report = optimize(DIRECTORY, mode, owner.device, table, disposable=True)
        assert report["features"] == base["checks"]["compact"]["features"]
        assert report["sites"] == base["checks"]["compact"]["sites"]
        assert report["parameters"]["total"] * 10 <= base["checks"]["dense"]["parameters"]["total"]
        tests[mode] = dict(**report, comparison=initial)
        del net
    assert bc == bind(pin, False)[0]
    cost = CONTROL.cost(owner, start, "check")
    write(CHECK, dict(bindings=bc, tests=tests, begin=before, cost=cost))
    print(sha(CHECK), cost, flush=True)


def admitted(pin, verify):
    if not pin or sha(CHECK) != pin:
        raise ValueError("Missing disposable probes")
    record = read(CHECK)
    bc, table, old = bind(FEED, verify)
    assert bc == record["bindings"] and set(record["tests"]) == set(ARMS)
    assert all(v["discarded"] and v["steps"] == 16 for v in record["tests"].values())
    return record, table


def train(owner, mode, pin):
    start = perf_counter()
    assert owner.gpus == (0,)
    weights, report = paths(mode)
    if weights.exists() or report.exists():
        raise FileExistsError("Preserve all fitted states")
    before = energy(owner.gpus)
    check, table = admitted(pin, True)
    model, t = optimize(DIRECTORY, mode, owner.device, table, disposable=False)
    prior = check["tests"][mode]
    assert all(t[k] == prior[k] for k in ["initial", "features", "arm", "parameters"])
    x, _ = next(batches(DIRECTORY, owner.device, 1))
    drift = compare(model, x[:256])
    with TemporaryDirectory(dir=source.DIR) as tmp:
        path = Path(tmp) / "weights.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(path))
        archived = load_file(str(path))
        assert all(torch.equal(t.cpu(), archived[k]) for k, t in model.state_dict().items())
        cost = CONTROL.cost(owner, start, "compact")
        row = dict(
            preflight=pin,
            training=t,
            weights=sha(path),
            bytes=path.stat().st_size,
            comparison=drift,
            begin=before,
            cost=cost,
        )
        path.rename(weights)
        write(report, row)
    print(mode, sha(report), cost, flush=True)


def restore(mode, pin, device):
    path, result = paths(mode)
    if not pin or sha(result) != pin:
        raise ValueError("Unverified classifier")
    info = read(result)
    probe, table = admitted(info["preflight"], False)
    record = info["training"]
    assert not record["discarded"] and record["steps"] == STEPS and record["arm"] == mode
    assert sha(path) == info["weights"]
    model = FrequencyCode(table[mode])
    state = load_file(str(path))
    if not torch.equal(state["direct"], model.direct):
        raise ValueError("Wrong direct assignment")
    model.load_state_dict(state, strict=True)
    assert checksum(model) == record["terminal"] and model.sizes() == record["parameters"]
    return model.requires_grad_(False).eval().to(device), info


def main(mode, pin):
    if not __debug__:
        raise RuntimeError("Assertions required")
    with job(0.73) as owner:
        if mode == "check":
            preflight(owner, pin)
        else:
            train(owner, mode, pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
