"""Independent membership and occurrence recount. No network or language weights."""

import sys
from time import perf_counter
from collections import Counter
import numpy as np
import orjson
from research import stream_dialogue_data as d
from research.stream_legend import sha, read, write
from research.stream_dialogue_panel import h, receipt, cpu
from radial.stream_foreign_words import FIRST, CLOSE, CONTENT, OPEN


def verify(pin):
    start = perf_counter()
    cg = cpu()
    out = d.OUT / "source-check.json"
    assert not out.exists()
    meta = d.authenticated(pin)
    families, planes, heads = d.panel.exclude(d.PANEL)
    prohibited = {v for case in read(d.panel.REPORT)["panel"] for v in case["images"]}
    pics = np.load(d.MEM / "ink.npy", mmap_mode="r", allow_pickle=False)
    keys = read(d.MEM / "keys.json")
    assert len(keys) == len(pics) == len(set(keys))
    assert not prohibited.intersection(keys)
    assert not planes.intersection({h(ary.tobytes()) for ary in pics})
    rows = np.load(d.MEM / "index.npy", allow_pickle=False)
    titles = {j: orjson.loads(x)["group"] for j, x in enumerate(d.panel.PRIOR.open("rb"))}
    history = {
        j: orjson.loads(x)[1]
        for j, x in enumerate((d.m.DIRECTORY / "fit.jsonl").open("rb"))
        if x.startswith(b'["chart-')
    }
    obj = np.fromfile(d.MEM / "objects", "<u4")
    assert set(obj) == set(range(len(pics)))
    used = 0
    ids = {arm: np.memmap(d.MEM / arm, "<u4", "r") for arm in d.ARMS}
    counts = Counter()
    cursors = Counter()
    slots = 0
    for r in rows:
        task = d.TASKS[r["task"]]
        index = int(r["row"])
        if task == "stages":
            assert history[index] not in heads
        if task in d.edition.TASKS:
            assert titles[index] not in families
        counts[task] += 1
        n = int(r["distinct"])
        assert r["object"] == used and len(set(obj[used : used + n])) == n
        used += n
        positions = []
        for arm in d.ARMS:
            s, a, b = map(int, (r[arm + "_start"], r[arm + "_question"], r[arm + "_answer"]))
            assert s == cursors[arm] and a + b <= 1025 and 1 <= b <= 320
            x = ids[arm][s : s + a + b].tolist()
            cursors[arm] += len(x)
            assert x[0] == OPEN and x[-1] == CLOSE
            assert all(i < CONTENT or arm == "direct" and FIRST <= i < FIRST + n for i in x[a:-1])
            images = [v - FIRST for v in x[:a] if v >= FIRST]
            assert len(images) == r["positions"] and set(images) == set(range(n))
            positions.append(images)
        assert positions[0] == positions[1]
        slots += len(positions[0])
    assert (
        counts == meta["tasks"]
        and len(obj) == used
        and all(len(v) == cursors[k] for k, v in ids.items())
    )
    write(
        out,
        dict(
            data=pin,
            checker=sha(__file__),
            original_matches=0,
            normalized_matches=0,
            subjects_in_charts=0,
            families_in_exercises=0,
            tasks=counts,
            objects=used,
            source_images=slots,
            words=cursors,
            cost=receipt(cg, start),
        ),
    )
    print(sha(out), slots, flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
