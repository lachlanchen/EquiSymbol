"""Keep the original two-rank writer objectives, with a smaller process allocator quota."""

from __future__ import annotations

from pathlib import Path
import os
import sys
import torch

from research.stream_legend import EVIDENCE, sha, read, write
from research.stream_runtime import job

LIMIT = 0.15
POLICY = "559f95b8143af566e7f0f1ec5a58376076d2290130655586932c8d56bb40654d"
CONTROL = EVIDENCE / "page-encoder/writing"
PROBE = {
    "separate": "47ed95a520044b67e2aca8afc2867791b899b97c1e52a2ff2dcc1650fa9e06bc",
    "whole": "e4c9c8eb1d9226442ad2f55de1c78f8401bf99e3b0c93dfda7ece2f93f39055b",
}


def answer_path(arm):
    if arm not in PROBE:
        raise ValueError("Unplanned fit")
    return CONTROL / ("reciprocal/separate" if arm == "separate" else "whole-ink") / "fit.json"


def allowed(arm, argv):
    pin_index = 2 if arm == "separate" else 3
    if (
        not __debug__
        or arm not in PROBE
        or len(argv) != (3 if arm == "separate" else 5)
        or argv[pin_index] != PROBE[arm]
        or sha(CONTROL / "allocation/policy.md") != POLICY
    ):
        raise ValueError("Verify trial and allocator record")
    return ([arm] + list(argv)) if arm == "separate" else list(argv)


def observe(owner):
    free, capacity = torch.cuda.mem_get_info(owner.device)
    return dict(
        free=free,
        capacity=capacity,
        allocated=torch.cuda.max_memory_allocated(owner.device),
        reserved=torch.cuda.max_memory_reserved(owner.device),
    )


def main(arm, *argv):
    args = allowed(arm, argv)
    out = CONTROL / f"allocation/{arm}.json"
    result = answer_path(arm)
    if out.exists() or result.exists():
        raise FileExistsError("Retain the first release")
    if arm == "separate":
        from research import train_stream_cursive as original
    else:
        from research import train_stream_whole_ink as original
    pins = {
        str(p): sha(p)
        for p in (Path(__file__), Path(original.__file__), Path("research/stream_runtime.py"))
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        raise ValueError("Two original boards required")
    with job(LIMIT) as owner:
        if owner.world != 2 or owner.gpus != (0, 1):
            raise ValueError("Unexpected devices")
        start = owner.objects(observe(owner))
        if owner.master:
            print("allocator", arm, LIMIT, start, flush=True)
        original.train(owner, *args)
        owner.barrier()
        end = owner.objects(observe(owner))
        if owner.master:
            record = read(result)
            if record["steps"] != 165707 or any(a["reserved"] > a["capacity"] * LIMIT for a in end):
                raise ArithmeticError("Exposure or quota")
            assert all(sha(k) == v for k, v in pins.items())
            write(
                out,
                dict(
                    phase=arm,
                    fraction=LIMIT,
                    policy=POLICY,
                    arguments=args,
                    files=pins,
                    initial=start,
                    terminal=end,
                    service=os.environ["INVOCATION_ID"],
                    fit=sha(result),
                    steps=record["steps"],
                    dedicated_boards=False,
                ),
            )
            print("allocation", sha(out), "fit", sha(result), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
