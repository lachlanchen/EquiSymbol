"""Direct conversion and two matched continuations on the original internal training order."""

from __future__ import annotations
import gc
import sys
import time
import cv2
import torch

from radial.stream_packed_brush import PackedBrush, restore
from research.stream_writing_draws import Draws, gpu, resources, SEED, END, SINGLE, GROUPS, stamp
from research.stream_packed_dictionary import reduce
from research.train_stream_writing import execute, order_check, save, load_dense, files
from research.select_stream_writing import selection, PUB
from research.stream_legend import sha, read, write

SUMMARY = PUB / "packing.json"
EXTRA = (
    "research/train_stream_packed_brush.py",
    "research/stream_packed_dictionary.py",
    "radial/stream_packed_brush.py",
)
GROUP = ("direct", "dense", "refit")


def center(pin):
    paths, doc = selection(pin)
    name = doc["outcome"]["selected"]
    return paths[name], dict(
        selected=name,
        name=sha(paths[name]),
        development=pin,
        draws=read(PUB / "fit.json")["pins"]["inputs"]["supplement"],
        programs={p: sha(p) for p in EXTRA},
    )


def seal(pin):
    if not __debug__ or sha(SUMMARY) != pin:
        raise ValueError("missing refits")
    rec = read(SUMMARY)
    path, pins = center(rec["pins"]["development"])
    assert pins == rec["pins"]
    paths = {"selected": path}
    assert tuple(rec["arms"]) == GROUP
    order = None
    for name, p in rec["arms"].items():
        weight, card, _ = files(name)
        assert sha(card) == p
        info = read(card)
        assert info["weights"] == sha(weight) and info["pins"] == pins
        if name == "direct":
            assert info["initial"] == pins["name"]
            stat = info["dictionary"]
            assert stat["table_ratio"] > 10
        else:
            assert info["method"] == name and info["steps"] == info["curve"][-1]["step"] == END
            assert (
                info["singles"] == END * SINGLE
                and info["groups"] == END * GROUPS
                and info["seed"] == SEED
            )
            assert info["parameters"] == stat["trainable" if name == "refit" else "dense"]
            assert info["initial"] == (pins["name"] if name == "dense" else sha(paths["direct"]))
            if order is not None:
                assert order == info["schedule_used"]
            order = info["schedule_used"]
        paths[name] = weight
    return paths, rec


def pack(run, cg, path, pins):
    t = time.perf_counter()
    out, card, _ = files("direct")
    assert not out.exists() and not card.exists()
    net = load_dense(path).eval().requires_grad_(False).to(run.device)
    torch.set_float32_matmul_precision("highest")
    converted, report = reduce(net)
    converted.eval().requires_grad_(False)
    print("dictionary", report["packed_bytes"], report["largest"], report["distinct_keys"], flush=True)
    mark = save(out, converted)
    check = restore(out, len(net.names)).eval().to(run.device)
    assert torch.equal(check.rows(), converted.rows())
    assert sha(path) == pins["name"]
    write(
        card,
        dict(
            weights=mark,
            initial=pins["name"],
            pins=pins,
            bytes=out.stat().st_size,
            dictionary=report,
            cost=resources(run, cg, t),
        ),
    )
    print("direct", sha(card), flush=True)
    return sha(card)


def fit(pin, *sealed):
    clock = time.perf_counter()
    cv2.setNumThreads(1)
    assert not SUMMARY.exists() and len(sealed) <= 3
    model, pins = center(pin)
    done = {}
    with gpu() as (run, cg):
        for j, arm in enumerate(GROUP):
            weight, card, _ = files(arm)
            t = time.perf_counter()
            if card.exists():
                if j >= len(sealed) or sha(card) != sealed[j]:
                    raise ValueError("old stage needs explicit pin")
                q = read(card)
                assert q["weights"] == sha(weight) and q["pins"] == pins
                done[arm] = sealed[j]
                continue
            if arm == "direct":
                done[arm] = pack(run, cg, model, pins)
            else:
                src = Draws(pins["draws"], "faces", run.device)
                order_check(src, "faces")
                ref = (
                    load_dense(model)
                    .eval()
                    .requires_grad_(False)
                    .to(run.device, memory_format=torch.channels_last)
                )
                compact = arm == "refit"
                if compact:
                    initial = files("direct")[0]
                    net = restore(initial, 24956)
                else:
                    initial = model
                    net = load_dense(initial)
                done[arm] = execute(
                    run,
                    cg,
                    pins,
                    arm,
                    net,
                    src,
                    END,
                    sha(initial),
                    resume=sealed[j] if j < len(sealed) else None,
                    ref=ref,
                    unpack=PackedBrush.rows if compact else None,
                )
                if compact:
                    assert (
                        stamp(net.names.cpu().numpy())
                        == read(files("direct")[1])["dictionary"]["address_hash"]
                    )
                del ref, src, net
            assert time.perf_counter() - t < 5400
            gc.collect()
            torch.cuda.empty_cache()
        assert center(pin)[1] == pins
        write(SUMMARY, dict(arms=done, pins=pins, cost=resources(run, cg, clock)))
        seal(sha(SUMMARY))
        print("sealed", sha(SUMMARY))


if __name__ == "__main__":
    fit(*sys.argv[1:])
