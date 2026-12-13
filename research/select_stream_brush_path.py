"""Interpolate compressed cameras on identical address tensors; choose on development only."""

from __future__ import annotations
from copy import deepcopy
import sys
import time

import torch
from safetensors.torch import save_file, load_file

from research import separate_stream_writing_weights as crossing
from research.select_stream_writing import apply, qualifies
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt
from radial import stream_packed_brush as pair
from radial import stream_shared_brush as triple

PUB = crossing.PUB.parent / "path"
ROOT = crossing.ROOT.parent / "path"
PLAN = "295fb809cce7d906a8d3fafb71353d388a95c0f0a198b50cd531a27e5500021b"
DIAG = "fdba12f5ab1d998a863d3ddd7d153aab48eb0f8f0db3facf965aadaa2caf5b96"
CHOICE = PUB / "selection.json"
MODEL = ROOT / "choice.safetensors"
OBS = ROOT / "development.jsonl.gz"
STRUCTURE = {"pair": ("direct", "refit"), "shared": ("shared_initial", "shared")}
ALPHABET = 24956


def interpolate(a, b, k):
    if type(a) is not type(b) or k not in range(5):
        raise ValueError("Same family and registered fraction only")
    if not torch.equal(a.names, b.names):
        raise ValueError("Different class addresses")
    x, y = a.state_dict(), b.state_dict()
    out = {}
    for name, p in x.items():
        q = y[name]
        if q.shape != p.shape or q.dtype != p.dtype:
            raise ValueError("Mismatched parameters")
        if k in (0, 4):
            out[name] = p if not k else q
        elif p.is_floating_point():
            out[name] = (((4 - k) * p.double() + k * q.double()) / 4).to(p.dtype)
        else:
            if not name.endswith("num_batches_tracked") and not torch.equal(p, q):
                raise ValueError("Cannot interpolate discrete parameters")
            out[name] = q
    net = deepcopy(a)
    net.load_state_dict(out, strict=True)
    return net.eval().requires_grad_(False)


def sizes(net):
    table = net.names.nbytes + net.atoms.nbytes
    original = len(net.names) * 128 * 4
    pc = sum(p.numel() for p in net.parameters())
    return dict(
        addresses=net.names.numel(),
        atoms=net.atoms.numel(),
        continuous=pc,
        entries=pc + net.names.numel(),
        table=table,
        old_table=original,
        ratio=original / table,
        bytes=sum(x.nbytes for x in net.state_dict().values()),
    )


def decision(row, controls, eff):
    gates = {k: qualifies(row, controls[k]) for k in ("faces", "dense")}
    return dict(versus=gates, eligible=eff["ratio"] >= 10 and all(v["eligible"] for v in gates.values()))


def choose(results):
    available = [k for k, v in results.items() if v["decision"]["eligible"]]
    if not available:
        return None
    return max(
        available,
        key=lambda k: (
            results[k]["scores"]["mean"],
            -results[k]["size"]["table"],
            -results[k]["quarters"],
        ),
    )


def network(k, path):
    f = {"pair": pair.restore, "shared": triple.restore}[k]
    return f(path, ALPHABET).eval().requires_grad_(False)


def verify(pin):
    if not __debug__ or not pin or sha(CHOICE) != pin:
        raise ValueError("A fixed development choice is required")
    meta = read(CHOICE)
    assert meta["plan"] == PLAN == sha(PUB / "plan.md")
    assert meta["program"] == sha(__file__) and meta["diagnosis"] == DIAG == sha(crossing.REPORT)
    assert meta["observations"] == sha(OBS)
    assert meta["selected"] == choose(meta["paths"])
    if meta["selected"]:
        z = meta["paths"][meta["selected"]]
        assert sha(MODEL) == meta["weights"] and sizes(network(z["family"], MODEL)) == z["size"]
    return meta


@torch.no_grad()
def run(rule):
    root = cpu()
    start = time.perf_counter()
    assert __debug__ and rule == PLAN == sha(PUB / "plan.md")
    assert not any(p.exists() for p in (CHOICE, OBS, MODEL))
    diag = read(crossing.REPORT)
    assert sha(crossing.REPORT) == DIAG and diag["source"] == sha(crossing.__file__)
    models, labels, counts, (sources, gold, groups, inventory), digests = crossing.get_sources()
    assert inventory == diag["inputs"] and digests == diag["models"]
    ROOT.mkdir(exist_ok=True, parents=True)
    paths = {}
    observations = []
    for kind, (a, b) in STRUCTURE.items():
        for k in range(5):
            name = kind + str(k)
            net = interpolate(models[a], models[b], k)
            sz = sizes(net)
            score, data = apply(net, sources, gold, groups)
            if k in (0, 4):
                original = a if not k else b
                assert score == counts[original]
                for key, r in data["fields"].items():
                    assert labels[original][key].tolist() == r["top"]
            gate = decision(score, counts, sz)
            print(
                name,
                [v["full_hits"] for v in score["records"].values()],
                score["threshold"],
                score["mean"],
                gate["eligible"],
                round(time.perf_counter() - start, 1),
                flush=True,
            )
            paths[name] = dict(family=kind, quarters=k, size=sz, scores=score, decision=gate)
            observations.append(dict(id=name, **data))
    selected = choose(paths)
    digest = None
    if selected:
        z = paths[selected]
        a, b = STRUCTURE[z["family"]]
        winner = interpolate(models[a], models[b], z["quarters"])
        save_file(winner.state_dict(), MODEL)
        digest = sha(MODEL)
        loaded = network(z["family"], MODEL)
        assert all(torch.equal(v, winner.state_dict()[n]) for n, v in load_file(MODEL).items())
        assert sizes(loaded) == z["size"]
    assert time.perf_counter() - start < 3600
    write(
        CHOICE,
        dict(
            plan=PLAN,
            program=sha(__file__),
            diagnosis=DIAG,
            inputs=digests,
            paths=paths,
            observations=save_rows(OBS, observations),
            selected=selected,
            weights=digest,
            cost=receipt(root, start),
        ),
    )
    verify(sha(CHOICE))
    print(selected, digest, sha(CHOICE), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
