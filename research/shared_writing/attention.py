"""Unpadded grouped-query attention versus the variable-length operation on real hardware."""

import torch
from torch.nn.functional import scaled_dot_product_attention as attention

from equisymbol.visual_dialogue import continuous
from research.reading_field import study as runtime
from . import study as s

SEED = 1200493
TOTAL = 6656


def lengths():
    return sorted(
        {2, 31, 64, 127, 6655}
        | {i + t for i in range(0, TOTAL, 128) for t in (1, 64, 128)}
    )


def check(device):
    generator = torch.Generator(device=device).manual_seed(SEED)

    def samples(*size):
        return torch.randn(
            *size, device=device, dtype=torch.bfloat16, generator=generator
        )

    rows = []
    first = torch.tensor([0, 1], device=device, dtype=torch.int32)
    for n in lengths():
        last = torch.tensor([0, n], device=device, dtype=torch.int32)
        cap = ((n + 127) // 128) * 128
        q = samples(1, 32, 1, 128)
        memory = samples(2, cap, 8, 128)
        k, v = (t[:n].transpose(0, 1).contiguous().unsqueeze(0) for t in memory)
        opts = dict(enable_gqa=True, scale=128**-0.5)
        kernel = (
            int(torch._fused_sdp_choice(q, k, v, **opts))
            if hasattr(torch, "_fused_sdp_choice")
            else -1
        )
        target = attention(q, k, v, **opts).flatten()

        def read():
            return continuous.variable(
                q, memory[0], memory[1], first, last, opts["scale"]
            ).flatten()

        observed = read()
        memory[:, n:].fill_(-44.5)
        altered = read()
        assert (
            observed.shape == target.shape == (4096,)
            and torch.isfinite(observed).all()
            and torch.isfinite(target).all()
        )
        rows.append(
            dict(
                n=n,
                cap=cap,
                kernel=kernel,
                values=observed.numel(),
                errors=int(
                    (observed.view(torch.int16) != target.view(torch.int16)).sum()
                ),
                max_abs=float((observed.float() - target.float()).abs().max()),
                unused_equal=torch.equal(
                    observed.view(torch.int16), altered.view(torch.int16)
                ),
            )
        )
    return rows


def certified(rows):
    return lengths() == [x["n"] for x in rows] and all(
        r["cap"] == 128 * ((r["n"] - 1) // 128 + 1)
        and r["errors"] == 0
        and r["values"] == 4096
        and r["max_abs"] == 0
        and r["unused_equal"]
        for r in rows
    )


def main():
    t = s.begin("attention", True)
    bound = s.bind(s.R / "attention.py")
    gpu = {}
    with runtime.device(gpu) as dev:
        rows = check(dev)
    passed = certified(rows)
    print("attention", len(rows), sum(x["errors"] for x in rows), passed)
    s.publish("attention", t, bound, rows=rows, passed=passed, seed=SEED, gpu=gpu)


if __name__ == "__main__":
    main()
