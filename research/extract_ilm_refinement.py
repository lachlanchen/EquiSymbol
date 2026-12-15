"""Derive both visual emission layers on the CPU, before the generation pass."""

from time import perf_counter
import sys
import torch

from radial.ilm.refinement import Refinement
from research import enroll_ilm_refinement as data, issue_ilm_singles as base
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

PANEL = "870e47d9079c1cc0ba2da454fad0df02c86872f87888c06b80f0f55fe9014cd2"
PIN = "aad8d8dcc3212f5f3932958358175fe7f3ebe8aa26676c58f22581afee8c4dec"
CONTROL = "41c8a3630e5e9dd174cd914b3a7e8fe9e72eea2d97a8ab5be7ad76b5ba6925aa"
PREVIOUS = "46d4b32d8c5611c8e5fcf47b8f5e8bba28c0735af42bf00e3930a3d69ddd715f"
EXPORT = data.BASE / "heads.json"
HEADS = ("full", "rank4")


def file(arm):
    if arm not in HEADS:
        raise ValueError("Undefined reduction")
    return data.LOCAL / (arm + ".safetensors")


def binding(panel, previous):
    if not __debug__ or panel != PANEL or previous != PREVIOUS:
        raise ValueError("Authenticate both cohorts")
    earlier = base.authenticated(previous)
    assert earlier["bindings"]["single"] == PIN and earlier["bindings"]["continued"] == CONTROL
    panel0 = data.authorize(panel)
    assert panel0["qualified"] and all(panel0["counts"][k]["retained"] == 256 for k in data.SPLITS)
    return dict(
        panel=panel,
        protocol=data.PROTOCOL,
        earlier=previous,
        full=earlier["bindings"]["heads"]["single"],
        base=base.fit.WRITER,
        code={k: sha(k) for k in ("radial/ilm/refinement.py", "research/extract_ilm_refinement.py")},
    )


def verify(pin):
    if not __debug__ or sha(EXPORT) != pin:
        raise ValueError("Missing emission receipt")
    info = read(EXPORT)
    assert info["bindings"] == binding(PANEL, PREVIOUS)
    for arm in HEADS:
        f = file(arm)
        assert sha(f) == info["files"][arm]["sha"] and f.stat().st_size == info["files"][arm]["bytes"]
    return info


def main(panel, previous):
    t = perf_counter()
    root = cpu()
    if EXPORT.exists() or any(file(k).exists() for k in HEADS):
        raise FileExistsError("Emissions already recorded")
    binds = binding(panel, previous)
    full = Refinement.extract(base.fit.files("single")[1], binds["full"])
    small, error = full.compress()
    result = {}
    for arm, net, n in zip(HEADS, (full, small), (82305, 2945), strict=True):
        assert net.count == n
        f = file(arm)
        with f.open("xb") as source:
            source.write(net.export())
        pin = sha(f)
        restored = Refinement.load(f, pin)
        assert restored.export() == net.export() and all(
            torch.equal(v, restored.arrays()[k]) for k, v in net.arrays().items()
        )
        result[arm] = dict(sha=pin, bytes=f.stat().st_size, rank=net.rank, parameters=net.count)
    elapsed = receipt(root, t)
    assert elapsed["seconds"] < 2700 and not elapsed["swap_bytes"]
    write(EXPORT, dict(bindings=binds, compression=error, files=result, cost=elapsed))
    print(sha(EXPORT), error, elapsed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
