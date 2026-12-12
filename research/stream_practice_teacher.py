"""A frozen Qwen3-VL vision teacher. No language calls or answer inputs."""

from __future__ import annotations
import sys
import time
import torch
from safetensors.torch import load_file, save_file

from radial.stream_foreign_vision import Individual
from radial.stream_visual_slots import REV, VisualSlots
from research.stream_foreign_features import compare, gpu, resources, signatures
from research.stream_practice import OUTPUT, LOCAL, assets
from research.stream_legend import write, sha

RESULT = OUTPUT / "teacher.json"
BANK = LOCAL / "teacher.safetensors"


@torch.inference_mode()
def run(pin):
    now = time.perf_counter()
    if RESULT.exists() or BANK.exists():
        raise FileExistsError(BANK)
    h, train, _, _ = assets(pin)
    bindings = signatures()
    gpu()
    x = torch.from_numpy(train).cuda()
    slots = VisualSlots.load(device="cuda")
    validation = compare(slots, x[:32])
    fn = Individual(slots.visual)
    torch.cuda.synchronize()
    first = time.perf_counter()
    z = torch.cat([fn(ids).cpu() for ids in x.split(256)], dim=0)
    elapsed = time.perf_counter() - first
    if z.shape != (len(train), 2048) or not z.isfinite().all() or bindings != signatures():
        raise ValueError("Invalid observations")
    # Store the uncentred output. All centring and scaling use training rows only.
    save_file({"raw": z.contiguous()}, str(BANK))
    if not torch.equal(load_file(str(BANK))["raw"], z):
        raise RuntimeError("raw observation drift")
    cost = resources(now)
    if cost["swap"] or cost["allocated"] > 21 * 2**30 or cost["wall_seconds"] > 2700:
        raise MemoryError(cost)
    write(
        RESULT,
        dict(
            inputs=pin,
            mask_sha256=h["train"],
            revision=REV,
            parameters=sum(p.numel() for p in slots.parameters()),
            verification=validation,
            extraction_seconds=elapsed,
            rows=len(train),
            dimensions=z.size(1),
            sha256=sha(BANK),
            cost=cost,
            implementation=sha(__file__),
            source=bindings,
        ),
    )
    print("complete", sha(RESULT), cost, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
