"""Matched refit. The two view tensors and cut targets are immutable."""

from __future__ import annotations

import os
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_run_camera import Reader
from research import reserve_stream_axis as src, train_stream_run_camera as original
from research.stream_runtime import job
from research.stream_legend import write, read, sha
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

OUT = src.PUBLIC / "fit.json"
FROZEN = src.PRIVATE / "camera.safetensors"
CAL = src.PRIVATE / "cal.npz"
SEED = original.SEED
CODE = ("research/train_stream_axis.py", *original.FILES)


def bind(pin):
    src.verify(pin)
    earlier = original.bind(src.ARRAYS)
    if earlier != read(original.OUT)["bindings"]:
        raise ValueError("The original training procedure is required")
    return dict(
        examples=pin, matched=src.PREVIOUS, seed=SEED, rule=src.POLICY, source={k: sha(k) for k in CODE}
    )


def arrays(mode, dev):
    x, a, c, t = original.arrays(mode, dev)
    y = torch.tensor(
        np.fromfile(src.DATA / (mode + ".labels"), dtype="u1"), device=dev, dtype=torch.long
    )
    assert y.shape == c.shape and y.min() == 0 and y.max() == 14
    changed = y != c
    info = read(src.SOURCE)["matched"][mode]
    assert torch.equal(y == 0, c == 0) and int(changed.sum()) == info["corrected"]
    assert ((y - c).abs()[changed] == src.cam.ORDER).all()
    assert torch.bincount(y, minlength=15).tolist() == info["classes"]
    return x, a, y, t


def order(log):
    assert log["parameters"] == 234318 and log["updates"] == 8192
    return [(m["step"], m["order"]) for m in log["epochs"]]


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Expected closed fit")
    record = read(OUT)
    assert record["bindings"] == bind(record["bindings"]["examples"])
    assert record["weights"] == sha(FROZEN) and record["cal"] == sha(CAL)
    net = Reader.open(FROZEN, record["weights"], record["calibration"]["threshold"])
    assert sum(p.numel() for p in net.network.parameters()) == record["training"]["parameters"]
    return record, net


def main(pin):
    if not __debug__ or any(f.exists() for f in (OUT, FROZEN, CAL)):
        raise ValueError("Preserve original state")
    with job(0.73) as owner:
        assert owner.gpus == (0,)
        start = perf_counter()
        admission = bind(pin)
        before = energy(owner.gpus)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model, log = original.fit(arrays("train", owner.device), owner.device)
        assert order(log) == order(read(original.OUT)["training"])
        cal = arrays("cal", owner.device)
        report, raw = original.validate(model, cal)
        after = energy(owner.gpus)
        file = FROZEN.with_suffix(".tmp")
        tmp = CAL.with_name("temporary.npz")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(file))
        np.savez(tmp, decision=raw)
        h = sha(file)
        deployed = Reader.open(file, h, report["threshold"], owner.device)
        # Recheck final features in the same memory format used for the validation.
        test = deployed.network.to(memory_format=torch.channels_last)
        stats, review = original.validate(test, cal)
        assert stats == report and np.array_equal(raw, review)
        cost = resources(start)
        assert not cost["swap"] and cost["cgroup_peak"] <= (12 << 30)
        assert cost["allocated"] <= (18 << 30) and cost["wall_seconds"] < 2700
        assert admission == bind(pin)
        file.rename(FROZEN)
        tmp.rename(CAL)
        write(
            OUT,
            dict(
                bindings=admission,
                invocation=os.environ["INVOCATION_ID"],
                training=log,
                calibration=report,
                weights=h,
                bytes=FROZEN.stat().st_size,
                cal=sha(CAL),
                energy=[before, after],
                cost=cost,
            ),
        )
        print(OUT, sha(OUT), report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
