"""One terminal fit from real print into the native language embedding space."""

from hashlib import sha256
from time import perf_counter
from pathlib import Path
import sys
import math

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from radial.ink_model import restore_language
from radial.stream_expansion import Expansion, MODES, directions
from research import train_stream_reading_layer as base
from research import prepare_stream_expansion as data
from research.stream_reading_batches import Sequence, trace, rate
from research.stream_expansion_loss import objective, fixture
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import sha, read, write

HERE = "research/train_stream_expansion.py"
MODEL = "radial/stream_expansion.py"
ALIGNED = "e951cd98829a222db4044fa638229ecbebb7566ef7b339c46fe03d2ca8e7e000"
TRUNK = "8fd19d0483c0d8a09ca4bfbb535371674e2b305836a32fdbcdca92a2bfb4d350"
OBS = "29c45d869e0f48cccd8a4af93484311500e03a0744b31aadc0025eb7ee469d61"
NATIVE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
METHOD = "125d147ac92a6f1191eb8f506d88e7f23a6e40fefb7595901866ec5e8599702a"
CARD = Path("evidence/stream-v1/assistant/model.json")
SEED = 438655


def bindings():
    path, _ = base.paths("field")
    language = read(CARD)
    key = language["language"]["file"]
    files = [
        HERE,
        MODEL,
        CARD,
        key,
        data.CARD,
        path,
        data.PUBLIC / "method.md",
        data.HERE,
        base.HERE,
        "radial/ink_model.py",
        "radial/stream_language.py",
        "radial/stream_reading_layer.py",
        "radial/stream_codec.py",
        "research/stream_expansion_loss.py",
        "research/stream_reading_loss.py",
        "research/stream_reading_batches.py",
        "research/stream_runtime.py",
        "research/stream_foreign_features.py",
    ]
    d = {str(p): sha(p) for p in files}
    if not __debug__ or (
        d[str(CARD)],
        d[str(path)],
        d[str(data.CARD)],
        d[str(data.PUBLIC / "method.md")],
    ) != (NATIVE, TRUNK, ALIGNED, METHOD):
        raise ValueError("Need original states and method")
    assert d[key] == language["bindings"][key]
    return d


def native(device):
    if sha(CARD) != NATIVE:
        raise ValueError("Wrong native language card")
    card = read(CARD)
    d = card["language"]
    net, a = restore_language(d["file"], d["config"], card["bindings"][d["file"]], device=device)
    assert a is None and sum(p.numel() for p in net.parameters()) == 79524480
    return net.eval().requires_grad_(False)


def build(mode):
    torch.manual_seed(SEED)
    net = Expansion(mode)
    _, init = base.paths("field")
    old = load_file(str(init))
    net.context.load_state_dict({k: v for k, v in old.items() if not k.startswith("head.")}, strict=True)
    return net


def paths(mode):
    if mode not in MODES:
        raise ValueError("Unknown fit")
    return data.PUBLIC / (mode + ".json"), data.LOCAL / (mode + ".safetensors")


def check(mode, digest):
    f, weights = paths(mode)
    if not __debug__ or sha(f) != digest:
        raise ValueError("Need terminal fit")
    doc = read(f)
    assert doc["bindings"] == bindings() and doc["weights"] == sha(weights)
    assert doc["mode"] == mode and not doc["cost"]["swap"]
    assert doc["draws"] == read(base.paths("field")[0])["draws"]
    return doc


class Batches(Sequence):
    def __init__(self, device, fit=True):
        super().__init__(device, fit)
        src = data.TABLE / (("fit" if fit else "dev") + ".u16")
        x = np.memmap(src, mode="c", dtype="<i2").reshape(len(self.corpus), data.SLOTS)
        self.tape = torch.from_numpy(x).to(device)

    def locations(self, width, ids):
        offs = self.location.index_select(0, torch.as_tensor(ids, device=self.device))
        r = torch.arange(width, device=self.device)[None, :]
        return offs[:, 0, None] + r * (r < offs[:, 1, None])

    def samples(self, w, ids, obs, styles):
        x, mask, _, targets, stamps = self.batch(w, ids, obs, styles)
        valid = targets[: mask.numel()].reshape_as(mask) != -100
        return x, mask, valid, self.tape[self.locations(w, ids)], stamps


def verify_schedule():
    doc = data.verify(ALIGNED)
    prior = base.check("field", TRUNK, OBS)
    base.verify(OBS)
    return doc, prior


def main(mode, method):
    t = perf_counter()
    out, weights = paths(mode)
    if out.exists() or weights.exists() or method != METHOD:
        raise ValueError("existing fit or wrong method")
    inputs = bindings()
    doc, prior = verify_schedule()
    meta = prior["passage"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with job(0.82) as run:
        if (
            run.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("One 4090 required")
        device = run.device
        torch.manual_seed(SEED)
        probe = fixture(device)
        print("fixture", probe, flush=True)
        net = build(mode)
        size = net.parameters_by_part()
        start = {k: v.detach().clone() for k, v in net.named_parameters()}
        net.train().to(device)
        seq = Batches(device)
        visual = load_file(str(base.FEATURES_DIR / "fit.safetensors"), device=str(device))
        obs, styles = visual["frozen"], visual["style"]
        shared = directions(native("cpu").dic()).to(device) if mode == "tied" else None
        assert len(seq.plan) == meta["steps"]
        opt = torch.optim.AdamW(
            [
                dict(params=list(net.context.parameters())),
                dict(params=[p for k, p in net.named_parameters() if not k.startswith("context.")]),
            ],
            lr=0.001,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
        )
        print("start", mode, size, len(seq.plan), round(perf_counter() - t, 2), flush=True)
        clock = perf_counter()
        stats = torch.zeros(7, device=device, dtype=torch.float64)
        ticks = torch.zeros(4, device=device, dtype=torch.int64)
        digest = sha256()
        cells = addresses = 0
        history = []
        total = len(seq.plan)
        for step, (w, ids) in enumerate(seq.plan, 1):
            trace(digest, w, ids)
            lr = rate(step, total)
            opt.param_groups[0]["lr"] = 0.25 * lr
            opt.param_groups[1]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, mask, valid, labels, marks = seq.samples(w, ids, obs, styles)
            with torch.autocast("cuda", torch.bfloat16):
                loss, summary = objective(net, x, mask, valid, labels, shared, fused=False)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            stats[:6] += summary
            stats[6] = torch.maximum(stats[6], norm.double())
            ticks += marks
            if step in (1, 16, 128, total) or step % 512 == 0:
                a, b, c, d, e, f, g = stats.tolist()
                assert all(math.isfinite(y) for y in (a, b, c, d, e, f, g))
                cells += int(a)
                addresses += int(d)
                item = dict(
                    step=step,
                    cells=int(a),
                    addresses=int(d),
                    rate=lr,
                    count_nats=b / max(1, a),
                    count_hits=int(c),
                    slot_nats=e / max(1, d),
                    slot_hits=int(f),
                    max_grad=g,
                    seconds=perf_counter() - t,
                    allocated=torch.cuda.max_memory_allocated(),
                )
                history.append(item)
                print(
                    "step",
                    step,
                    "count/label",
                    round(c / max(1, a), 4),
                    round(f / max(1, d), 4),
                    "cells/s",
                    int(cells / (perf_counter() - clock)),
                    "s",
                    round(item["seconds"], 2),
                    "peak",
                    item["allocated"],
                    flush=True,
                )
                if item["allocated"] > 21 * 2**30 or item["seconds"] > 14400:
                    raise RuntimeError("Run exceeds allocation")
                stats.zero_()
        seconds = perf_counter() - clock
        assert digest.hexdigest() == meta["order"] and ticks.tolist() == prior["draws"]
        target = doc["fit"]["starts"][1]
        assert cells == sum(target) and addresses == sum(i * n for i, n in enumerate(target))
        state = {k: v.detach().contiguous().cpu() for k, v in net.state_dict().items()}
        changes = {k: int(state[k].ne(start[k]).sum()) for k in start}
        assert all(v.isfinite().all() for v in state.values()) and sum(changes.values()) > 0
        tmp = weights.with_suffix(".partial")
        save_file(state, str(tmp))
        test = Expansion(mode)
        test.load_state_dict(load_file(str(tmp)), strict=True)
        assert all(torch.equal(state[k], v) for k, v in test.state_dict().items())
        assert inputs == bindings() and data.verify(ALIGNED) == doc
        cost = resources(t)
        if (
            cost["wall_seconds"] > 14400
            or cost["allocated"] > 21 * 2**30
            or cost["cgroup_peak"] > 20 * 2**30
            or cost["swap"]
        ):
            raise RuntimeError("Outside limits")
        result = dict(
            mode=mode,
            bindings=inputs,
            weights=sha(tmp),
            bytes=tmp.stat().st_size,
            observations=OBS,
            seed=SEED,
            parameters=size,
            changes=changes,
            probe=probe,
            order=digest.hexdigest(),
            steps=step,
            draws=ticks.tolist(),
            cells=cells,
            addresses=addresses,
            pass_seconds=seconds,
            history=history,
            framework=torch.__version__,
            cost=cost,
        )
        tmp.rename(weights)
        write(out, result)
        print("sealed", mode, sha(out), result["weights"], seconds, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
