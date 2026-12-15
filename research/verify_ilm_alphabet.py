"""Recount impression coordinates and threshold decisions by integral products."""

import sys
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from math import ceil
import torch
import numpy as np

from research import probe_ilm_alphabet as source
from research import prepare_ilm_impressions as data
from research.stream_legend import sha, write, read

RESULT = source.OUT / "verification.json"


@torch.no_grad()
def embed(net, masks):
    rows = []
    for i in range(0, len(masks), 256):
        a = np.frombuffer(b"".join(masks[i : i + 256]), np.uint8).reshape((-1, 32, 32)).copy()
        rows.append(net(torch.from_numpy(a).float() / 255).numpy().copy())
    return np.concatenate(rows)


def check(query, keys, rows, mode):
    integral = mode != "full"
    if integral:
        query, keys = (np.rint(x.clip(-1, 1) * np.float32(127)).astype(np.int32) for x in (query, keys))
    else:
        query, keys = (x.astype("d") for x in (query, keys))
    diff = 0
    divisor = 127**2 if integral else 1
    for i in range(0, len(query), 64):
        x = query[i : i + 64]
        # Integer operands are bounded and products are accumulated without FP casts.
        table = (
            np.einsum("nk,mk->nm", x, keys, optimize=False)
            if integral
            else (x @ keys.T).astype(np.float32)
        )
        aligned = rows[i : i + len(x)]
        k = np.arange(len(x))
        left = table.argmax(axis=1)
        val = table[k, left]
        table[k, left] = -(10**8)
        right = table.argmax(axis=1)
        sec = table[k, right]
        assert [a[mode]["position"] for a in aligned] == left.tolist()
        assert [a[mode]["other"] for a in aligned] == right.tolist()
        for name, v in [("score", val), ("runner_up", sec), ("gap", val.astype("d") - sec)]:
            diff = max(
                diff,
                float(np.max(abs(v.astype("d") / divisor - np.array([a[mode][name] for a in aligned])))),
            )
    assert diff == 0
    return dict(address_pairs=len(query), comparisons=len(query) * len(keys), max_drift=diff)


def verify(g, truth, rows, coords, miss, cut):
    seen = np.array([k not in miss for k in truth])
    a, b = (np.array([r[m]["position"] for r in rows]) for m in ("full", "byte"))
    t = np.array([coords[k] for k in truth])
    assert t.tolist() == [r["gold"] for r in rows]
    assert g["float"]["count"] == (a == t).sum() and g["byte"]["count"] == (b == t).sum()
    assert g["agree"]["count"] == (a == b).sum()
    assert g["improved"] == ((a != t) & (b == t)).sum() and g["worsened"] == ((a == t) & (b != t)).sum()
    score, gap = (np.array([r["partial"][key] for r in rows]) for key in ("score", "gap"))
    s = score > cut["score"]
    m = gap > cut["margin"]
    agree = np.array([r["included"] == r["partial"]["position"] for r in rows])
    for kind, kept in dict(forced=np.ones_like(seen), score=s, gap=m, both=s & m).items():
        h = g["reduced"][kind]
        assert kept.tolist() == [r["accept"][kind] for r in rows]
        for key, flag, group in [
            ("covered", kept & seen, seen),
            ("correct", agree & kept, seen),
            ("precision", agree & kept, kept & seen),
            ("false_accept", kept & ~seen, ~seen),
        ]:
            assert h[key]["count"] == flag.sum() and h[key]["n"] == group.sum()


def main(pin):
    root = data.cpu()
    start = perf_counter()
    if not __debug__ or sha(source.RESULT) != pin or RESULT.exists():
        raise ValueError("Require original print-only results")
    record = read(source.RESULT)
    assert record["private"] == sha(source.ROWS) and record["thresholds"] == sha(source.CAL)
    b = record["bindings"]
    model, ids, mapping, bindings, _ = source.restore(
        *(b[k] for k in ("grade", "recount", "served", "plan"))
    )
    assert b == bindings
    book, _, _ = data.alphabet()
    labels = sorted(book, key=lambda c: sha256(("hand-gallery/" + str(c)).encode()).hexdigest())
    miss = set(
        c for c in labels if int(sha256(("ilm-absent-1/" + str(c)).encode()).hexdigest(), 16) % 4 == 0
    )
    available = [c for c in labels if c not in miss]
    coords = {c: i for i, c in enumerate(labels)}
    sub = {c: i for i, c in enumerate(available)}
    all_keys = embed(model, [book[c] for c in labels])
    limited = embed(model, [book[c] for c in available])
    panels = {}
    ledger = read(source.ROWS)
    assert tuple(ledger) == data.PANELS
    for face, rows in ledger.items():
        targets = [ids["calibration" if face == "long" else "transfer"][i] for i in mapping[face]]
        data0 = (data.BANK / (face + ".u8")).read_bytes()
        assert len(data0) == 1024 * len(rows) == 1024 * len(targets)
        query = embed(model, [data0[i : i + 1024] for i in range(0, len(data0), 1024)])
        assert [r["included"] for r in rows] == [sub.get(k) for k in targets]
        panels[face] = {
            name: check(query, keys, rows, name)
            for name, keys in (("full", all_keys), ("byte", all_keys), ("partial", limited))
        }
        if face == "long":
            calibration = [r["partial"] for c, r in zip(targets, rows, strict=True) if c in miss]
            n = len(calibration)
            threshold = ceil(95 * (n + 1) / 100) - 1
            cut = {
                k: sorted(r[key] for r in calibration)[threshold]
                for k, key in [("score", "score"), ("margin", "gap")]
            }
            assert n == record["n"] and cut == record["cutoff"] == read(source.CAL)["cutoff"]
        verify(record["panels"][face], targets, rows, coords, miss, cut)
        print(face, panels[face], flush=True)
    usage = data.receipt(root, start)
    assert usage["seconds"] < 2700 and not usage["swap_bytes"]
    write(
        RESULT,
        dict(
            result=pin,
            program=sha(Path(__file__)),
            panels=panels,
            cutoff=cut,
            all=len(labels),
            missing=len(miss),
            cost=usage,
        ),
    )
    print(sha(RESULT))


if __name__ == "__main__":
    main(*sys.argv[1:])
