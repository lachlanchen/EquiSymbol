"""Recover dialogue cell boundaries on the CPU, with no predictor in the loop."""

from collections import Counter
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from safetensors.numpy import load_file

from research import stream_visual_dialogue as d
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from research import stream_episodes as original
from research.stream_page_index import FILE as DECODER

LIMITS = ((256, 64), (512, 128), (768, 256), (1024, 512), (1536, 768), (2048, 1024), (4096, 2048))


def summary(items):
    return dict(
        items=int(len(items)),
        input=int(items["s"].sum()),
        reply=int(items["t"].sum()),
        input_max=int(items["s"].max(initial=0)),
        reply_max=int(items["t"].max(initial=0)),
    )


def check(a, b):
    if not np.array_equal(a, b):
        raise ArithmeticError("Dialogue coverage")


def partition(storage, manager, part, folder):
    rows = original.rows(part, storage)
    count = np.zeros((2, d.PAD + 1), dtype="<u8")
    assert rows.dtype == original.ROWS and (np.diff(rows["file"].astype(int)) >= 0).all()
    offsets = np.searchsorted(rows["file"], np.arange(len(storage["sources"]) + 1))
    stats = Counter()
    seen = 0
    items = []
    offset = 0
    groups = []
    rng = np.random.default_rng(8122900)
    for j, s in enumerate(storage["sources"]):
        p = original.symbols(s)
        first, last = offsets[j : j + 2]
        if first < last:
            a = rows[first:last]
            raw = original.table(s)
            b = raw[a["row"]]
            check(a["n"], b["n"])
            check(a["offset"], b["offset"])
            check(a["loss"], b["loss"])
            g = np.column_stack((a["offset"], a["n"], np.arange(first, last, dtype="<u4"))).astype(
                "<u4", order="C"
            )
            x, m = manager.index(p, g, count, capacity=int(a["parts"].sum()))
            assert m["turns"] == a["parts"].sum() and m["loss"] == a["loss"].sum()
            final = x[(x["kind"] & 2) > 0]
            check(final["row"], g[:, 2])
            check(final["n"], g[:, 1])
            check(final["where"], g[:, 0])
            picks = {
                0,
                len(x) - 1,
                int(x["s"].argmax()),
                int(x["t"].argmax()),
                int(x["kind"].argmin()),
                *map(int, rng.choice(len(x), min(40, len(x)), replace=False)),
            }
            for k in sorted(picks):
                item = x[k]
                start = int(item["where"])
                prompt, answer = manager.independent(p[start : start + int(item["n"])])
                ix, iy = manager.gather(p, x[k : k + 1], len(prompt) + 1, len(answer) + 1)
                check(ix[0], [*prompt, d.PAD])
                check(iy[0], [*answer, d.PAD])
                seen += 1
            block = dict(origin=j, task=s["task"], episodes=len(a), **summary(x), **m)
            groups.append(block)
            x["where"] += offset
            items.append(x)
            stats.update(m)
        offset += len(p)
        assert offset < 2**32
    items = np.concatenate(items)
    assert len(items) == len(rows) + stats["lookups"] - stats["terminal_lookups"]
    assert items["s"].sum() == count[0].sum() and items["t"].sum() == count[1].sum()
    assert count[1, d.END] == len(items) and count[1, d.END + 12] == stats["lookups"]
    assert count[1, d.END + 8] == stats["lookups"]
    data = dict(
        episodes=len(rows),
        **stats,
        **summary(items),
        storage=offset,
        probes=seen,
        all_supervised_previous=stats["supervised"] - len(items),
        sources=groups,
        physical=[int(f[: d.END].sum()) for f in count],
        distinct=[int((f[: d.END] > 0).sum()) for f in count],
        ranges={},
        counts=[],
    )
    for s, t in LIMITS:
        valid = (items["s"] <= s) & (items["t"] <= t)
        data["ranges"][str(s) + "x" + str(t)] = summary(items[valid])
    for group in original.SETS:
        origin = [i for i, h in enumerate(storage["sources"]) if h["task"].startswith(group + "/")]
        valid = np.isin(rows["file"][items["row"]], origin)
        tab = items[valid]
        data["counts"].append(
            dict(
                collection=group,
                **summary(tab),
                longest_fits=summary(tab[(tab["s"] <= 4096) & (tab["t"] <= 2048)]),
                lookups=int((tab["kind"] & 1).sum()),
            )
        )
    np.save(folder / (part + ".npy"), items, allow_pickle=False)
    np.save(folder / (part + "-counts.npy"), count, allow_pickle=False)
    print(
        part,
        {k: data[k] for k in ("episodes", "items", "input", "reply", "probes", "lookups")},
        flush=True,
    )
    return data, count[:, : d.END].sum(0)


def main(rule):
    start = perf_counter()
    cg = cpu()
    if rule != d.RULE or d.ROWS.exists() or d.HERE.exists():
        raise ValueError("Need the registered first count")
    book = d.strict()
    manager = d.Archive()
    inputs = {
        str(path): sha(path)
        for path in (
            d.METHOD,
            original.RELEASE,
            d.TYPED,
            DECODER,
            "research/stream_page_index.py",
            "research/stream_visual_dialogue.py",
            d.SOURCE_CODE,
            "research/index_stream_visual_dialogue.py",
            "research/stream_episodes.py",
            "research/stream_legend.py",
            "research/stream_turns.py",
            "radial/stream_codec.py",
            "radial/stream_dialogue.py",
            "research/emit_stream_inline.py",
            original.ASSETS / "bytes.json",
        )
    }
    print("inputs", len(inputs), flush=True)
    d.HERE.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=d.HERE.parent, prefix="dialogue-rows-") as tmp:
        out = Path(tmp) / "rows"
        out.mkdir()
        summary, fit = partition(book, manager, "fit", out)
        validation, dev = partition(book, manager, "dev", out)
        cached = load_file(d.TYPED)["keys"]
        known = np.zeros(len(fit), bool)
        known[cached] = True
        observed = known.copy()
        paint = np.zeros_like(known)
        paint[cached[:34840]] = True
        sources = {}
        for key, arr in (("fit", fit), ("dev", dev)):
            more = np.flatnonzero((arr > 0) & ~known)
            sources[key] = dict(
                distinct=int((arr > 0).sum()),
                cache=int(arr[observed].sum()),
                all_cells=int(arr.sum()),
                additional=int(len(more)),
                amended_cells=int(arr[more].sum()),
                already_printed=int(arr[paint].sum()),
            )
            known[more] = True
        assert all(sha(path) == h for path, h in inputs.items())
        files = {p.name: sha(p) for p in sorted(out.iterdir())}
        result = dict(
            method=rule,
            inputs=inputs,
            binary=manager.binary,
            fit=summary,
            dev=validation,
            coverage=sources,
            files=files,
            cost=receipt(cg, start),
        )
        print("coverage", sources, flush=True)
        os.rename(out, d.HERE)
    write(d.ROWS, result)
    print("index", sha(d.ROWS), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
