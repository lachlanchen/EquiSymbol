"""Recount compact optical choices from Walsh packets, source frames and held labels.

This checks the immutable local archive without importing the learned modules, packer or grader.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import math
import numpy as np

from radial.stream_folio import Folio

HERE = Path("evidence/stream-v1/ancient/recurrent")
RAW = Path(".local/stream-v1/ancient")
CHECKS = {
    "fit": "98a3256c826bd44b404e26009b78cc57aad0506b39f8b19bdced2eb66590fd19",
    "freeze": "ea4d017d9cc7972db891146d97af325125a148796ad524247583577b44abd86c",
    "result": "8b79655da07f61ea6d65f12abf1a0d0f9dffb45d6ef7bb5f4cb8a604e1a922ef",
    "cpu": "be98d403c35a9d7760a2a3f124eff2fee9d5ecf2e62513ee06c64dcde15e2cbe",
    "cuda": "71579cb40f0b5d72626939ef68240f8131f3584919ff103906176c34e45cad17",
}
DEPLOY = Path("models/glyph-stream/reading/stencils/eye.bin")


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file, pin):
    assert sha(file) == pin, file
    return json.loads(file.read_bytes())


def frame(file, stamp):
    assert sha(file) == stamp["sha"]
    with ZipFile(file) as zip:
        assert zip.testzip() is None
        photo = Folio.join(zip.read(n) for n in zip.namelist())
    assert photo.fingerprint == stamp["fingerprint"] and len(photo) == stamp["cells"]
    assert all(c.text is None for c in photo.cells)
    return [c.digest for c in photo.cells]


def decode(raw, size, count):
    # Independently enumerate each possible sign pattern for each of the two digits.
    side = 8
    while side * side < size:
        side *= 2
    width = side // 8
    assert len(raw) == 2 * width * count
    codes = {}
    for digit in range(side):
        bits = "".join(str((digit & i).bit_count() % 2) for i in range(side))
        codes[int(bits, 2).to_bytes(width, "big")] = digit
    assert len(codes) == side
    parts = [codes[raw[i : i + width]] for i in range(0, len(raw), width)]
    out = [left * side + r for left, r in zip(parts[::2], parts[1::2], strict=True)]
    assert max(out) < size
    return out


def contrast(a, b, keys, expected):
    by_name = defaultdict(list)
    events = Counter()
    for name, y, z in zip(keys, a, b, strict=True):
        diff = int(y) - int(z)
        by_name[int(name)].append(diff)
        events[diff] += 1
    totals = Counter(sum(v) / len(v) for v in by_name.values())
    grid = np.array(sorted(totals))
    n = len(by_name)
    gen = np.random.Generator(np.random.PCG64(20270131))
    counts = gen.multinomial(n, [totals[i] / n for i in grid], size=10000)
    delta = sum(v * w for v, w in totals.items()) / n
    ci = np.quantile(counts @ grid / n, [0.025, 0.975])
    assert math.isclose(delta, expected["mean"], abs_tol=1e-14)
    assert np.allclose(ci, expected["interval"], rtol=0, atol=1e-14)
    assert (events[1], events[-1]) == (expected["gains"], expected["losses"])
    return [events[1], events[-1], delta, *ci.tolist()]


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    records = {k: read(HERE / (k + ".json"), v) for k, v in CHECKS.items()}
    graded, freeze = records["result"], records["freeze"]
    assert graded["freeze"] == CHECKS["freeze"] and freeze["fit"] == CHECKS["fit"]
    assert sha(DEPLOY) == freeze["package"] and DEPLOY.stat().st_size == 35448
    assert sha(HERE / "addresses.jsonl.gz") == freeze["ledger"]
    groups = defaultdict(list)
    with gzip.open(HERE / "addresses.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            groups[r["panel"]].append(r)
    old = read(
        HERE.parent / "outside/sources.json",
        "53044aaf53a235a4d23ec70ccd04a2444f0f3e15ba5c2ae1aeb1645b8650c34e",
    )
    extra = read(HERE / "reservation.json", freeze["reservation"])
    refs = frame(RAW / "outside/reference.zip", old["reference"])
    queries = {
        "original": frame(RAW / "outside/probe.zip", old["probe"]),
        "light": frame(RAW / "recurrent/light.zip", extra["light"]),
    }
    truth = read(RAW / "outside/truth.json", old["truth"])
    thin = read(RAW / "recurrent/light.json", extra["truth"])
    selected = thin["query_positions"]
    assert len(set(selected)) == 2257 and [truth["targets"][j] for j in selected] == thin["targets"]
    golden = {"original": truth["targets"], "light": thin["targets"]}
    novel = RAW / "reading/novel.npz"
    spec = read(
        HERE.parent / "reading/sources.json",
        "3ff64ab8f35d17f4df2b1d56a7378f35d6f6c45aefbf9f08ef7cf53385fdad16",
    )
    assert sha(novel) == spec["files"]["novel.npz"]
    with np.load(novel, allow_pickle=False) as arr:
        golden["multiple"] = arr["addresses"].tolist()
        queries["multiple"] = [sha256(g.tobytes()).hexdigest() for g in arr["images"]]
    answer_count = seen = 0
    all_hits = {}
    totals = {}
    comparisons = {}
    for k, target in golden.items():
        rows = groups[k]
        score = graded["results"][k]
        assert [r["query"] for r in rows] == queries[k]
        assert [r["index"] for r in rows] == list(range(len(target)))
        assert len(rows) == score["n"] and len(set(target)) == score["identities"]
        hits = all_hits[k] = {}
        totals[k] = {}
        for name, ledger in freeze["panels"][k].items():
            baseline = None
            for moved, key in enumerate(["natural", "moved"]):
                stem = RAW / "recurrent/signed" / f"{k}-{name}-{key}"
                packet = stem.with_suffix(".bin")
                assert sha(packet) == ledger[key]["packet"]
                n = ledger["entries"]
                positions = decode(packet.read_bytes(), n, len(rows))
                assert positions == [r["arms"][name][key]["address"] for r in rows]
                physical = [(v - moved) % n for v in positions]
                if moved:
                    assert physical == baseline
                else:
                    baseline = physical
                answer_count += len(physical)
                if k != "multiple":
                    saved = frame(stem.with_suffix(".zip"), ledger[key]["frames"])
                    assert (
                        saved
                        == [refs[v] for v in physical]
                        == [r["arms"][name][key]["answer"] for r in rows]
                    )
                    seen += len(saved)
            hits[name] = [u == v for u, v in zip(baseline, target, strict=True)]
            totals[k][name] = sum(hits[name])
            assert totals[k][name] == score["arms"][name]["correct"]
        comparisons[k] = {
            arm: contrast(hits["small"], hits[arm], target, score["paired"][arm])
            for arm in ("large", "raw")
        }
    for name, example in graded["examples"].items():
        k, event = name.split("/")
        index = next(
            j
            for j, pair in enumerate(zip(all_hits[k]["small"], all_hits[k]["large"]))
            if ("both" if all(pair) else "neither" if not any(pair) else "gain" if pair[0] else "loss")
            == event
        )
        assert example["index"] == index
        for meta in example["files"].values():
            assert sha(HERE / "examples" / meta["name"]) == meta["sha"]
    for arm, delta in graded["light_minus_original"].items():
        contrast(
            all_hits["light"][arm],
            [all_hits["original"][arm][j] for j in selected],
            golden["light"],
            delta,
        )
    assert answer_count == 40146 and seen == 27432
    speedup = {}
    for kind in ("cpu", "cuda"):
        record = records[kind]
        assert record["result"] == CHECKS["result"]
        for batch, values in record["features"].items():
            speedup[kind + ";" + batch] = np.median(values["large"]["sweeps"]) / np.median(
                values["small"]["sweeps"]
            )
    delivery = records["cpu"]["delivery"]
    assert not any(v["batch_changes"] for v in delivery.values())
    speedup["return"] = (
        delivery["large"]["response"]["median_ns"] / delivery["small"]["response"]["median_ns"]
    )
    out = dict(
        pins=CHECKS,
        code=sha(Path(__file__)),
        scalars=records["fit"]["parameters"],
        package=sha(DEPLOY),
        verified_choices=answer_count,
        recovered_rgba=seen,
        counts=totals,
        comparisons=comparisons,
        rates=speedup,
    )
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
