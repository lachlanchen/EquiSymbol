"""Localize any score change before using the reader on held material."""

from __future__ import annotations
import os
import sys
from pathlib import Path

from . import study as s
from .study import c
from . import train as t
from .train import torch, m

BEFORE = "b9f6442030a4179baf955b0428352502eb4a0fccadfe63ae55b0a6df72c6ac28"
LOG = "bc3d14b2980eec82e3699a2e60881bdac2b1f868b7069f22376764dbfc63a589"
RECEIPT = s.A / "diagnosis.json"
EVIDENCE = s.W / "first-export" / "conserve.safetensors"


def deterministic(on):
    torch.use_deterministic_algorithms(on)
    assert torch.are_deterministic_algorithms_enabled() == on


def compare(ref, other):
    assert (
        torch.equal(torch.isfinite(ref), torch.isfinite(other))
        and not torch.isnan(other).any()
    )
    sel = ref != other
    delta = (ref[sel] - other[sel]).abs()
    r = dict(
        size=sel.numel(),
        changed=sel.sum().item(),
        maximum=float(delta.max()) if len(delta) else 0.0,
        failed=(delta > 1e-4 + 1e-4 * ref[sel].abs()).sum().item(),
    )
    if ref.ndim == 2:
        r["different_winners"] = (ref.argmax(1) != other.argmax(1)).sum().item()
    return r


def run_net(net, f, data, bf=True, reference=None):
    store = {}

    def pooled(layer, args):
        store["pool"] = args[0].detach()
        return None if reference is None else (reference,)

    handle = net.message.register_forward_pre_hook(pooled)
    try:
        with torch.autocast("cuda", torch.bfloat16, enabled=bf):
            a, b = net.terms(f, *data)
            y, z = m.lift(a, b, data[0])
    finally:
        handle.remove()
    return store | dict(run=a, mark=b, normalized=y, flat=z)


def contrast(one, two):
    return {k: compare(lhs, two[k]) for k, lhs in one.items()}


@torch.no_grad()
def run(trial):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    t0 = c.start()
    old, b = s.read("trial", trial)
    assert old["reset"] and not s.path("fit").exists() and not RECEIPT.exists()
    c.check(EVIDENCE, BEFORE)
    trace = Path(".local/stream-v1/equisymbol-interval-fibres-fit.log")
    c.check(trace, LOG)
    text = trace.read_text()
    assert (
        "fit 10796 335002 826.17" in text
        and "Mismatched elements: 29596 / 1966080" in text
    )
    base = dict(
        file=BEFORE,
        log=LOG,
        completed=10796,
        seconds=826.17,
        matched_first_winners=True,
        changed_above_tolerance=29596,
        total=1966080,
        maximum=0.07535171508789062,
        process_exit=1,
        host_peak=9285263360,
        cpu_seconds=839.643551,
    )
    with t.job(0.94) as owner:
        p = t.Prior.load(s.STOCK / "embedding.npy", device=owner.device)
        ds = t.Course(s.INITIAL, owner.device)
        assert old["sample"][0] == t.select(ds)[0] == 0
        f = ds[0][0]
        nets = []
        for _ in range(2):
            net = m.CutReader()
            net.load_state_dict(t.load_file(str(EVIDENCE)), strict=True)
            net.to(owner.device).eval()
            nets.append(net)
        signature = t.signature(nets[0])
        assert signature == t.signature(nets[1]) != old["initial"]
        data = t.context(p, f)
        results = {}
        for mode, bf, on in [
            ("original", True, False),
            ("single_precision", False, False),
            ("deterministic", True, True),
        ]:
            deterministic(on)
            first = run_net(nets[0], f, data, bf)
            rr = []
            for j in range(6):
                other = run_net(nets[j % 2], f, data, bf)
                rr.append(contrast(first, other))
            fixed = [
                contrast(first, run_net(nets[j % 2], f, data, bf, first["pool"]))
                for j in range(3)
            ]
            print(mode, "reload", rr[1], "fixed", fixed[1], flush=True)
            results[mode] = dict(same_instance_then_reload=rr, fix_pool_only=fixed)
        deterministic(True)
        ok = all(
            r["changed"] == 0
            for row in results["deterministic"]["same_instance_then_reload"]
            for r in row.values()
        )
        if ok:
            ret = t.export(nets[0], "conserve", False, f, p)
            assert ret["signature"] == signature
        gpu = owner.usage()
    b |= c.pins([s.R / "recover.py"])
    h = c.save(
        RECEIPT,
        dict(
            stage="diagnosis",
            bindings=b,
            signature=signature,
            original=base,
            results=results,
            repeatable=ok,
            trained_only=True,
            rows=len(f.words),
            gpu=gpu,
            cost=c.cost(t0),
        ),
    )
    RECEIPT.chmod(0o644)
    print("diagnosis", h, ok)


if __name__ == "__main__":
    run(*sys.argv[1:])
