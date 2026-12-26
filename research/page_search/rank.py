"""Choose pages from independent question images, close all paths before writing."""

from collections import Counter
import sys
from time import perf_counter

import torch

from equisymbol.visual_dialogue import page_search as p
from research.reading_field import study as device
from research.visual_dialogue import common as c, learn
from . import features, study as s

LEDGER = s.W / "rank.jsonl.gz"
INDEX = s.W / "library.dat"


def submit(results):
    n = len(results)
    if n < 2:
        raise ValueError("Each library needs at least two pages")
    for i, (pair, views) in enumerate(results):
        assert len(views) == 2
        for j, rows in enumerate(views):
            # Compare the same target page under the next source's question,
            # with the same slot. Reuse its intact ranking exactly.
            donor = results[(i + 1) % n][1][j]["packed"]
            row = rows | dict(other=donor, donor=results[(i + 1) % n][0])
            yield dict(pair=pair, index=i, slot=j, **row)


def project(rows, read, net):
    initial = (
        p.Alphabet(net.mean.cpu(), net.scale.cpu())
        .eval()
        .requires_grad_(False)
        .to(net.mean.device)
    )
    banks = {k: [] for k in s.FAMILIES}
    index = bytearray()
    t = perf_counter()
    marks = Counter()
    for k, r in enumerate(rows):
        z = read(k).to(net.mean.device)
        separate = z.split(r["sizes"])
        direct = tuple(net.standardized(x) for x in separate)
        dense = tuple(net(x) for x in separate)
        left = tuple(initial(x) for x in separate)
        packed = p.pack(dense[0].argmax(-1))
        assert torch.equal(packed, net.encode(z[: len(direct[0])]))
        record = dict(
            pair=k,
            origin=r["row"],
            library=r["library"],
            sizes=r["sizes"],
            offset=len(index),
        )
        index.extend(packed.cpu().numpy().tobytes())
        for mode, item in [
            ("packed", packed),
            ("dense", dense[0]),
            ("initial", packed),
            ("direct", direct[0]),
        ]:
            marks[mode] += item.nbytes
        banks[r["library"]].append(
            (
                record,
                dict(
                    packed=(packed, *dense[1:]),
                    dense=dense,
                    initial=(p.pack(left[0].argmax(-1)), *left[1:]),
                    direct=direct,
                ),
            )
        )
    assert (
        len(index)
        == marks["packed"]
        == marks["dense"] // 128
        == marks["direct"] // 2048
    )
    torch.cuda.synchronize()
    return banks, index, dict(marks), perf_counter() - t


def read_library(items):
    pages = {k: [obj[k][0] for _, obj in items] for k in s.READERS[:-1]}
    results = []
    clocks = Counter()
    for i, (record, turns) in enumerate(items):
        pair = []
        for pos in (1, 2):
            views = {}
            for k in s.READERS[:-1]:
                torch.cuda.synchronize()
                t = perf_counter()
                views[k] = p.solve(
                    turns[k][pos], pages[k], packed=k in ("packed", "initial")
                )
                torch.cuda.synchronize()
                clocks[k] += perf_counter() - t
            # Score both paths on the dense winner. Different paths at each
            # endpoint are intentional, even when the selected page agrees.
            cert = p.check_path(
                turns["dense"][pos], pages["dense"], views["dense"], views["packed"]
            )
            pair.append(
                {k: v.record() for k, v in views.items()} | dict(certificate=cert)
            )
        results.append((record["pair"], pair))
        if (i + 1) % 32 == 0:
            print(record["library"], i + 1, "page pairs", flush=True)
    return list(submit(results)), dict(clocks)


@torch.inference_mode()
def main(pin):
    t = s.begin("rank", True)
    fit = s.read("fit", pin)
    enc = s.read("features", fit["features"])
    bound = fit["bindings"] | s.bind(s.path("fit"), s.R / "rank.py", s.WEIGHTS)
    gpu = {}
    dims = []
    outcomes = []
    clocks = {}
    with features.reader(enc, "panel") as (rows, read), device.device(gpu) as dev:
        net = p.Alphabet.restore(c.check(s.WEIGHTS, fit["weights"]).read_bytes(), dev)
        assert learn.digest(net.state_dict()) == fit["terminal"]
        banks, payload, space, project_s = project(rows, read, net)
        for lib in s.FAMILIES:
            items = banks[lib]
            results, clocks[lib] = read_library(items)
            dims.extend(x[0] for x in items)
            outcomes.extend(results)
    assert len(dims) == 320 and len(outcomes) == 640
    index = c.install(INDEX, lambda stream: stream.write(payload))
    key = c.rows(LEDGER, outcomes)
    s.publish(
        "rank",
        t,
        bound,
        fit=pin,
        ledger=key,
        index=index,
        sizes=dims,
        bytes=space,
        projection_s=project_s,
        clock_s=clocks,
        cases=len(outcomes),
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
