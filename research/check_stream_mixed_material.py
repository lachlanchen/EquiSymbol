"""Recount image word budgets and compare both arms on every submitted byte."""

from collections import Counter
import json
from pathlib import Path
import time
import numpy as np

from radial.stream_codec import START, END, ASSISTANT, V, LIMIT, StreamCodec
from research.stream_legend import ASSETS, write, sha
from research.stream_mixed_material import DIRECTORY, PUBLIC, verified, PARTS, TASKS

PIN = "69eb04bdbf3f60aa1c047a77ffbc5fa23929e33df7002bbc681f84540c34fe32"
DEST = PUBLIC / "training_check.json"


def draw_bytes(vocabulary, handles, ids):
    return b"".join(vocabulary[x] if x < V else handles[x - V] for x in ids)


def identities(meta):
    if meta[0] == "find":
        return [r[0] for r in meta[2]]
    if meta[0] in ("letter", "whole"):
        return [r[0] for r in meta[2]]
    if meta[0].startswith("copy_"):
        return [meta[2][0]]
    return []


def count():
    start = time.monotonic()
    data = verified(PIN)
    if DEST.exists():
        raise ValueError("Do not repeat a sealed check")
    c = StreamCodec.load(ASSETS / "bytes.json")
    vocabulary = c.vocabulary + tuple(bytes((255, j)) for j in range(V - LIMIT))
    handles = tuple(f"[G{k+1}]".encode() for k in range(128))
    shapes = []
    pix = set()
    for line in (DIRECTORY / "originals.jsonl").open():
        part, where, key = json.loads(line)
        assert key not in pix
        pix.add(key)
        shapes.append((part, where[0]))
    assert len(shapes) == data["images"]
    result = {}
    families = {}
    for part in PARTS:
        idx = np.load(DIRECTORY / (part + ".npy"), allow_pickle=False)
        bank = np.memmap(DIRECTORY / (part + ".u32"), mode="r", dtype="<u4")
        stream = [
            np.memmap(DIRECTORY / (part + "." + tag + ".u16"), mode="r", dtype="<u2")
            for tag in ("v", "h")
        ]
        census = Counter()
        uses = Counter()
        families[part] = set()
        row = 0
        off = [0, 0]
        physical = set()
        with (DIRECTORY / (part + ".jsonl")).open() as f:
            for record, (lo, n, num, tid, zh, vp, vi, vo, hp, hi, ho) in zip(
                f, idx.tolist(), strict=True
            ):
                assert lo == row and off == [vp, hp]
                off[0] += vi + vo
                off[1] += hi + ho
                src = bank[row : row + n].tolist()
                assert len(src) == n == len(set(src)) and 1 <= n <= 128
                assert all(shapes[i] == (part, "history" if tid == 1 else "omni") for i in src)
                physical.update(src)
                row += n
                visual = stream[0][vp : off[0]].tolist()
                text = stream[1][hp : off[1]].tolist()
                assert vi + vo <= 1025 and hi + ho <= 1025 and 1 < vo <= 48 and 1 < ho <= 48
                assert visual[0] == text[0] == START and visual[vi - 1] == text[hi - 1] == ASSISTANT
                assert visual[-1] == text[-1] == END
                inputs = [i - V for i in visual[:vi] if i >= V]
                assert len(inputs) == num and list(dict.fromkeys(inputs)) == list(range(n))
                assert all(i < LIMIT or V <= i < V + n for i in visual[vi:-1])
                assert all(i < LIMIT for i in text[hi:-1])
                address = [i - V for i in visual[vi:] if i >= V]
                assert address
                assert draw_bytes(vocabulary, handles, visual[:vi]) == draw_bytes(
                    vocabulary, handles, text[:hi]
                )
                assert draw_bytes(vocabulary, handles, visual[vi:]) == draw_bytes(
                    vocabulary, handles, text[hi:]
                )
                census.update(
                    rows=1,
                    images=len(address),
                    aliases=int(n < num),
                    visual=vi + vo - 1,
                    handles=hi + ho - 1,
                    vreply=vo,
                    hreply=ho,
                    zh=zh,
                )
                uses[TASKS[tid]] += 1
                families[part].update(identities(json.loads(record)))
        assert row == len(bank) and off == [len(v) for v in stream]
        h = data["requests"][part]
        for task, num in uses.items():
            assert h[task]["count"] == num
        for tag, k in (("visual", "v"), ("handles", "h")):
            assert h[k]["context"] == census[tag] and h[k]["supervised"] == census[k + "reply"]
        assert census["images"] == sum(h[k]["sources"]["training reply images"] for k in TASKS)
        result[part] = dict(
            counters=dict(census),
            tasks=dict(uses),
            distinct_inputs=len(physical),
            language_families=len(families[part]),
        )
    if families["dev"] & families["fit"]:
        raise ValueError("Overlap in the drawn text families")
    write(
        DEST,
        dict(
            training=PIN,
            source=sha(Path(__file__)),
            result=result,
            shared_families=0,
            shapes=len(pix),
            seconds=time.monotonic() - start,
        ),
    )
    print(DEST, sha(DEST), result)


if __name__ == "__main__":
    count()
