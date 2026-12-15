"""Bind the handwriting predictions and repeated lookup times before accessing the key."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from research import prepare_ilm_hands as data, emit_ilm_hands as run
from research.stream_legend import sha, read, write


def arrays(arm, name):
    return np.load(run.HOME / arm / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def banks(arm):
    return (*run.BOTH, "uncentered") if arm == run.VISION else run.BOTH


def verify(arm, pin, exp):
    report = run.point(arm)
    if sha(report) != pin:
        raise ValueError("Run digest differs")
    record = read(report)
    assert record["bindings"] == exp and record["arm"] == arm
    names = {"queries", "active", "warm_batch", "warm_single"}
    if arm == run.VISION:
        names.update(("shift", "queries_unshifted"))
        assert len(record["checks"]) == 2 and min(d["min_cos"] for d in record["checks"]) >= 0.999
    for field in banks(arm):
        names.update((field, field + "_positions", field + "_scores"))
    assert record["files"] == {n + ".npy": sha(run.HOME / arm / (n + ".npy")) for n in names}
    assert record["n"] + record["empty"] == data.TOTAL and record["k"] == data.N
    assert record["cost"]["allocated"] < 18 * 2**30 and not record["cost"]["swap"]
    assert record["key_bytes"] == data.N * 4 * record["dim"]
    assert arrays(arm, "queries").shape == (record["n"], record["dim"])
    for v in banks(arm):
        assert arrays(arm, v).shape == (data.N, record["dim"])
        top = arrays(arm, v + "_positions")
        scores = arrays(arm, v + "_scores")
        assert top.shape == scores.shape == (record["n"], 5)
        assert np.isfinite(scores).all() and np.all(np.diff(scores, axis=1) <= 0)
        assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all() and 0 <= top.min() <= top.max() < data.N
        assert (np.diff(top, axis=1)[np.diff(scores, axis=1) == 0] > 0).all()
        assert record["ranking"][v]["scores"] == record["n"] * data.N
    actual = arrays(arm, "one_positions")[:, 0]
    for k, n in (("single", 64), ("batch", 2048)):
        x = record["benchmark"][k]
        key = arrays(arm, "warm_" + k)
        assert x["choices"] == [sha256(key.tobytes()).hexdigest()] * 5 and key.shape == (n,)
        assert x["agreement"] == int((key == actual[:n]).sum())
        assert (
            len(x["times"]) == 5 and min(x["times"]) > 0 and x["median"] == float(np.median(x["times"]))
        )
    return record


def compare(rows):
    d, q = rows["detached"], rows["qwen"]

    def fraction(field):
        return q[field] / d[field]

    cost = {}
    for k in ("single", "batch"):
        p = q["benchmark"][k]
        r = d["benchmark"][k]
        cost[k] = dict(
            n=p["n"],
            detached=r["median"],
            qwen=p["median"],
            factor=p["median"] / r["median"],
            separated=min(p["times"]) / max(r["times"]),
        )
    return dict(
        weights=q["encoder"]["parameters"] / d["encoder"]["parameters"],
        bytes=q["encoder"]["weight_bytes"] / d["encoder"]["weight_bytes"],
        key_bytes=fraction("key_bytes"),
        model_and_keys=(q["encoder"]["weight_bytes"] + q["key_bytes"])
        / (d["encoder"]["weight_bytes"] + d["key_bytes"]),
        one_reference_build=fraction("one_seconds"),
        second_bank_build=fraction("many_seconds"),
        encoding=fraction("query_seconds"),
        **cost,
    )


def validate(source, model, pins):
    b = run.bindings(source, model)
    if len(pins) != len(run.ARMS):
        raise ValueError("Need all five measurement programs")
    ledger = dict(zip(run.ARMS, pins, strict=True))
    # The four completed runs preceded the short-batch correction. Bind
    # them exclusively to the original producer, never to a wildcard.
    first = "1f128d597b318a785ef6c11655e74af080901473411967537c649a3091c17989"
    proof = "43077db7d2f6fd389b7cfe3478875297fda596aa6b35259e8586e30eeb323de7"
    correction = data.PUB / "batches.json"
    assert sha(correction) == proof
    source_check = read(correction)
    assert (
        source_check["prior"] == first
        and source_check["fixed"]["different"] == 0
        and source_check["center_drift"] == 0
    )
    assert source_check["prep"] == source and source_check["freeze"] == model
    names = dict(b["programs"])
    assert "research/emit_ilm_hands.py" in names
    names["research/emit_ilm_hands.py"] = first
    original = dict(b, programs=names)
    rows = {arm: verify(arm, p, b if arm == run.VISION else original) for arm, p in ledger.items()}
    assert rows[run.VISION]["reference_drift"] == 0
    items = np.fromfile(data.BANK / data.QUERY, np.uint8).reshape(data.TOTAL, -1)
    active = np.flatnonzero(items.max(1))
    boards = []
    for k, r in rows.items():
        assert np.array_equal(active, arrays(k, "active"))
        for sample in r["energy_mJ"]:
            if "boards" in sample:
                boards.append(sample["boards"][0]["uuid"])
    assert len(set(boards)) <= 1
    return dict(
        source=source,
        print_ledger=model,
        program=sha(Path(__file__)),
        receipts=ledger,
        batch_validation=proof,
        active=len(active),
        empty=data.TOTAL - len(active),
        compared=compare(rows),
        board_common=bool(boards) and len(boards) == len(rows) * 2,
    )


def authenticate(pin):
    if not __debug__ or sha(run.FROZEN) != pin:
        raise ValueError("Need the joint digest")
    f = read(run.FROZEN)
    check = validate(f["source"], f["print_ledger"], [f["receipts"][k] for k in run.ARMS])
    assert check == {k: v for k, v in f.items() if k != "cost"}
    return f


def main(source, model, *pins):
    start = perf_counter()
    root = data.cpu()
    if run.FROZEN.exists():
        raise FileExistsError(run.FROZEN)
    result = validate(source, model, pins)
    cost = data.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(run.FROZEN, dict(**result, cost=cost))
    print(sha(run.FROZEN), result["compared"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
