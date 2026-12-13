"""Recount the paired responses using explicit picture addresses and raw image hashes."""

from collections import Counter, defaultdict
from hashlib import sha256
import struct
import sys
import time

import numpy as np

from radial.stream_codec import V, END
from research import register_stream_neighbor as spec
from research import emit_stream_neighbor as run
from research import score_stream_neighbor as grade
from research.stream_neighbor_sources import cpu, receipt, sha, write, load_rows

VERIFY = spec.PUB / "verification.json"


def photos(index, bank):
    ids = set()
    with bank.open("rb") as raw:
        for record in index:
            assert record["offset"] == raw.tell()
            a, b = record["shape"]
            rgba = raw.read(4 * a * b)
            assert len(rgba) == 4 * a * b
            body = sha256(struct.pack("<II", a, b) + rgba).hexdigest()
            assert body == record["sha"] and body not in ids
            ids.add(body)
        assert raw.read(1) == b""


def extracted(q):
    if q is None:
        return None
    banks = q["bank"]
    assert len(set(banks)) == len(banks)
    occ = [banks[j - V] for j in q["prompt"] if j >= V]
    assert tuple(dict.fromkeys(occ)) == tuple(banks)
    assert len(q["prompt"]) + 7 <= 1024
    return occ


def table_ref(goal, sets, pages, seq):
    index, t = divmod(seq, 32)
    row, condition = divmod(t, 4)
    case = ("second", "shift", "rotate", "exact")[condition]
    assert (index, row, case) == (goal["table"], goal["row"], goal["phase"])
    keys, queries, values = [], [], []
    for entry in sets[index]:
        p = pages[entry["source"]]
        addr = p["pairs"][entry["pair"]]
        k = addr["pos"]
        other, j = addr["donor"]
        keys.append(p["reference"][k])
        queries.append(pages[other]["reference"][j])
        values.append(p["reference"][k + 1])
        assert entry["signs"] == [keys[-1], queries[-1], values[-1]]
    assert len(set(keys + queries + values)) == 24
    d = 1 if condition == 1 else 0
    sim = []
    for i in range(8):
        k = (i + 5 * (condition == 2)) % 8
        sim.extend([keys[k], values[k - d]])
    sim.append((keys if condition == 3 else queries)[row])
    return sim, values[row - d]


def labels(pairs, pages, goal, seq):
    index, b = divmod(seq, 12)
    stage, b = divmod(b, 6)
    c, r = divmod(b, 3)
    src, query = pairs[index]
    layer = ("reference", "automatic")[stage]
    cue = ("alternate", "identical")[c]
    role = ("before", "same", "after")[r]
    pos = query["pos"]
    other, idx = query["donor"]
    donor = pages[other]
    assert src["id"] != other and src["group"] == donor["group"]
    assert donor["cells"][idx]["scalar"] == src["cells"][pos]["scalar"] is not None
    probe = donor["reference"][idx]
    assert probe != src["reference"][pos]
    assert (layer, cue, role, index, pos, index % 2) == tuple(
        goal[k] for k in ("layer", "cue", "role", "pair", "position", "language")
    )
    assert goal["source"] == src["id"] and goal["group"] == src["group"]
    live = src[layer]
    take = dict(src["relation"]).get if stage else lambda j: j
    at = take(pos + r - 1)
    selected = probe if not c else (None if take(pos) is None else live[take(pos)])
    assert (at, selected, take(pos)) == (goal["goal"], goal["provided"], goal["focus"])
    status = goal["status"]
    if status == "missing_repeat":
        assert c and stage and selected is None
    elif status == "empty":
        assert not live
    elif status == "oversize":
        assert selected is not None and live
    else:
        assert status == "available" and live and selected is not None
    return (live + [selected] if status == "available" else None), (live[at] if at is not None else None)


def action_hit(event, inputs, target, index, report):
    acts = event["actions"]
    one = len(acts) == 2 and acts[-1] == END and acts[0] >= V
    got = inputs["bank"][acts[0] - V] if one else None
    if one:
        expected = sha256(b"folio/1" + bytes.fromhex(index[got]["sha"])).hexdigest()
        assert report["surface"] == expected and report["chosen"] == got
    assert (
        report["eos"] == (acts[-1] == END) and event["field"]["mode_changes"] == report["field_changes"]
    )
    assert report["confidence"] == (one and min(event["logps"]) > -np.log(2))
    return got is not None and got == target


def outcomes(g, question, event, row, wanted, answer, index):
    assert extracted(question) == wanted and answer == g["target"]
    for k, v in g.items():
        assert row[k] == v
    hit = {}
    for k, prev in row["grades"].items():
        assert prev["asked"] == (wanted is not None)
        assert prev["available"] == (wanted is not None and answer is not None)
        if wanted is None:
            hit[k] = False
        elif k.startswith("key_"):
            h = event["matches"][k[4:]]
            assert 0 <= h < len(wanted) - 1
            j = h + {"before": -1, "same": 0, "after": 1}[g["role"]]
            out = wanted[j] if 0 <= j < len(wanted) - 1 else None
            assert prev["chosen"] == out
            hit[k] = answer is not None and out == answer
        else:
            hit[k] = action_hit(event["answers"][k], question, answer, index, prev)
        assert hit[k] == prev["success"]
    return hit


def ci(x, draws, value):
    array = np.array(x)
    assert np.allclose(array, value["by_book"], rtol=0, atol=1e-15)
    assert (array > 0).sum() == value["wins"] and (array < 0).sum() == value["losses"]
    interval = np.percentile(sum(array[j] for j in draws.T) / len(x), [2.5, 97.5])
    np.testing.assert_allclose(value["interval"], interval, rtol=0, atol=1e-14)
    assert abs(value["mean"] - sum(x) / len(x)) < 1e-14


def audit_panel(rows, r):
    totals = Counter()
    pooled = defaultdict(Counter)
    supports = Counter()
    for a, b, c in zip(rows[::3], rows[1::3], rows[2::3], strict=True):
        g = a[0]["group"]
        supports[g] += 1
        for arm in a[1]:
            both = a[1][arm] and c[1][arm]
            pooled[g][arm] += int(both)
            totals["both", arm] += int(both)
            totals["joint", arm] += int(both and b[1][arm])
            for key, h in (a, b, c):
                totals[key["role"], arm] += int(h[arm])
    assert r["n"] == sum(supports.values())
    draws = np.random.Generator(np.random.PCG64(841502)).integers(
        0, len(supports), size=(10000, len(supports))
    )
    ratios = {}
    for arm in r["both"]:
        for k in ("both", "joint"):
            assert totals[k, arm] == r[k][arm]
        for role, v in r["roles"].items():
            assert totals[role, arm] == v["correct"][arm]
        ratios[arm] = np.array([pooled[j][arm] / supports[j] for j in sorted(supports)])
        ci(ratios[arm], draws, r["book_accuracy"][arm])
    for k, z in r["differences"].items():
        first, second = k.split("_minus_")
        ci(ratios[first] - ratios[second], draws, z)
    return len(ratios) + len(r["differences"])


def main(pin):
    c = cpu()
    start = time.perf_counter()
    s = grade.verified(pin)
    frozen, manifest, _, out = run.frozen(s["freeze"])

    def load(path):
        return list(load_rows(path, manifest["private"][path.name]))

    saved = load_rows(grade.GRADES, s["records"])
    pages = {p["id"]: p for p in load(spec.PAGES)}
    tables = load(spec.TABLES)
    index = load(spec.INDEX)
    photos(index, spec.BANK)
    assert len(index) == manifest["photos"]
    pairs = []
    for orig in pages.values():
        assert all(
            index[j]["sha"] == v["sha"] for v, j in zip(orig["cells"], orig["reference"], strict=True)
        )
        value = sha256(
            b"folio/1" + b"".join(bytes.fromhex(index[j]["sha"]) for j in orig["automatic"])
        ).hexdigest()
        assert value == orig["automatic_hash"]
        pairs.extend((orig, q) for q in orig["pairs"])
    assert len(pairs) == manifest["enrollment"]["selected"]
    groups = defaultdict(list)
    matrix = []
    selections = 0
    surfaces = 0
    for i, (x, key, event, row) in enumerate(
        zip(load(spec.QUESTIONS), load(spec.KEY), out, saved, strict=True)
    ):
        assert i == x["id"] == key["id"] == event["id"] == row["id"]
        if i < len(pairs) * 12:
            wanted, answer = labels(pairs, pages, key, i)
        else:
            wanted, answer = table_ref(key, tables, pages, i - 12 * len(pairs))
        result = outcomes(key, x["observation"], event, row, wanted, answer, index)
        selections += len(result)
        surfaces += sum(
            v[-1:] == [END] and len(v) == 2 and v[0] >= V
            for v in [p["actions"] for p in event["answers"].values()]
        )
        if key["mode"] == "page":
            groups[key["layer"], key["cue"]].append((key, result))
        else:
            matrix.append(result)
    assert len(groups) == 4
    intervals = sum(audit_panel(g, s["page"][stage][cue]) for (stage, cue), g in groups.items())
    assert len(matrix) == len(tables) * 32
    if matrix:
        target = s["table"]["answers"]
        for name in matrix[0]:
            for j, h in enumerate(["second", "shift", "rotate", "exact"]):
                assert sum(x[name] for x in matrix[j::4]) == target[h][name]
            both = sum(all(x[name] for x in matrix[i : i + 3]) for i in range(0, len(matrix), 4))
            assert both == target["all_three"][name]
    stats = dict(
        pairs=len(pairs),
        tables=len(tables),
        queries=len(out),
        decisions=selections,
        physical_returns=surfaces,
        drawings=len(index),
        intervals=intervals,
        pages=len(pages),
    )
    assert frozen["data"] == sha(run.OUTPUT) and time.perf_counter() - start < 3600
    write(VERIFY, dict(code=sha(__file__), result=pin, checked=stats, cost=receipt(c, start)))
    print(stats, sha(VERIFY), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
