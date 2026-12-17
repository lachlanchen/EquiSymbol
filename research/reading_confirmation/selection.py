"""Admit one complete visual reader before any evaluation request reaches a model."""

from pathlib import Path
from time import perf_counter
import sys

from equisymbol.visual_system import VisualSystem
from research.alphabet_attention import emit as stream
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.page_flow import compare as cost
from . import requests as q, reserve as r, analysis as a

OUT = r.PUBLIC / "selection.json"
STOCK = r.PUBLIC.parent / "one-model" / "reading.json"
MODEL = r.PRIVATE.parent / "one-model" / "reading" / "model"
STOCK_SHA = "2da2f00523ea2eb7fcaf41e7587ffc85eea10e7896c4bff65098cddf999fb7c3"
FAST = stream.PUBLIC / "result.json"
FAST_SHA = "17d1a19180323651fe7790a2da3a30e54c31659028336edad1efaf919722662d"


RULE = "9a101a546f252e4e2deea91c4127a41f6b1e2f0f61b58cdb48287fc498e312b8"


def execution(receipt):
    """Allow an alternate execution only on byte parity and paired acceleration."""
    if sha(r.PUBLIC / "model.md") != RULE:
        raise ValueError("The visual deployment rule changed")
    trial = read(cost.t.TRIAL)
    if sha(cost.t.TRAIN) != trial["ledger"] or trial["bindings"]["previous"] != read(FAST)["answers"]:
        raise ValueError("Training trial on different inputs")
    if not trial["admitted"]:
        if sha(cost.t.TRIAL) != receipt:
            raise ValueError("The failed preflight itself must be supplied")
        return False
    if sha(cost.OUT) != receipt:
        raise ValueError("The signed performance check is required")
    evidence = read(cost.OUT)
    assert evidence["bindings"] == cost.authenticate(sha(cost.t.TRIAL), FAST_SHA)[2]
    assert evidence["ledger"] == sha(cost.LOG)
    return permitted(evidence)


def permitted(evidence):
    d = evidence["decision"]
    agree = evidence["result"]
    paired = evidence["comparison"]
    permit = (
        agree["calls"] == agree["identical"] == 4096
        and agree["scans"] == 1024
        and d["same_device"]
        and d["repeatable"]
        and d["parameters"] == 21_156_826
        and all(paired[v]["ratio"] > 1 for v in ("clean", "jpeg"))
    )
    if permit is not d["deploy"]:
        raise ValueError("Inconsistent page reader deployment test")
    return permit


def sources(winner):
    if not __debug__ or sha(STOCK) != STOCK_SHA:
        raise ValueError("Missing the installed system")
    v = read(STOCK)
    assert all(sha(p) == h for p, h in v["code"].items())
    assert all(
        sha(MODEL / k) == s["sha256"] and (MODEL / k).stat().st_size == s["bytes"]
        for k, s in v["files"].items()
    )
    assert v["architecture"] == dict(
        scanner="local", spans="original", drawing="shared", pen="guided", reuse=True
    )
    old = dict(
        inference="ordinary",
        release=STOCK_SHA,
        archive=v["digest"],
        parameters=v["inventory"]["total"],
        storage=sum(z["bytes"] for z in v["files"].values()),
    )
    if sha(FAST) != FAST_SHA:
        raise ValueError("The Interaction benchmark changed")
    use_flow = execution(winner)
    studied = read(FAST)
    assert (
        studied["decision"]["deploy"] is True
        and studied["transfer"] == v["pins"]["reading-transfer/result.json"]
    )
    results = stream.closed(studied["answers"])
    spec = results["models"]["streamed"]
    assert spec["inventory"]["total"] == studied["decision"]["total"]
    return {
        a.CANDIDATE: dict(
            inference="runs",
            page="flow" if use_flow else "streamed",
            clock=winner,
            release=FAST_SHA,
            archive=studied["answers"],
            parameters=spec["inventory"]["total"],
            auxiliary=spec["derived_bytes"],
        ),
        a.BASELINE: old,
    }


def restore(spec, device):
    if spec["release"] == STOCK_SHA:
        model = VisualSystem.load(MODEL, spec["archive"], device=device)
        inventory = model.inventory()
        assert inventory == read(STOCK)["inventory"]
        return model, inventory, stream.base.hash_cells(model.layer.eye.register), 0
    if spec["release"] == FAST_SHA:
        bundle = read(stream.STUDY.freeze)
        model, inventory = stream.transfer.load(bundle["bindings"]["assembly"], "interaction", device)
        cls = {"flow": cost.t.f.FlowReader, "streamed": stream.AlphabetReader}[spec["page"]]
        reader = cls(model, capture=device.type == "cuda")
        register = stream.base.hash_cells(reader.register)
        assert register == bundle["register"] and inventory == bundle["models"]["streamed"]["inventory"]
        return reader, inventory, register, reader.aux_bytes
    raise ValueError("No such reader")


def choice(plan, winner):
    if not __debug__ or sha(q.OUT) != plan:
        raise ValueError("Original paired requests required")
    return dict(
        plan=plan,
        winner=winner,
        methods=sources(winner),
        code={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(p)
            for p in [
                __file__,
                *stream.CODE,
                *cost.t.CODE,
                cost.__file__,
                r.PUBLIC / "model.md",
                str(r.PUBLIC / "protocol.md"),
                *(
                    str(Path(__file__).with_name(f + ".py"))
                    for f in ("analysis", "emit", "grade", "requests", "generator")
                ),
            ]
        },
    )


def verified(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Deployment receipt differs")
    item = read(OUT)
    b = item["bindings"]
    assert b == choice(b["plan"], b["winner"])
    return b


def main(plan, winner):
    t = perf_counter()
    c = cpu()
    if any(
        (r.PUBLIC / n).exists()
        for n in ("freeze.json", "generator.json", "selection.json", "result.json")
    ):
        raise FileExistsError("Select once before evaluation")
    q.inputs(plan)
    b = choice(plan, winner)
    write(OUT, dict(bindings=b, cost=receipt(c, t)))
    print("selected", list(b["methods"]), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
