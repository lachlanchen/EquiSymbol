"""Independent count from seven likelihood ledgers and authenticated, private test joins.

Every primary score and all bootstrap endpoints are checked against the public result.
No weights, inference or change to the development selection.
"""

from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path
import gzip
import sys
import time

import cv2
import numpy as np
import orjson

from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUB = Path("evidence/stream-v1/handwriting/recognition")
LOCAL = Path(".local/stream-v1/handwriting/recognition")
CHECK = PUB / "verification.json"
MODELS = ("parent", "repeat", "faces", "vision", "direct", "dense", "refit")
D = ("stust", "bei", "tie", "history")
P = "041e1c96941a6c10b7952660b18a60fccc40ee7a85fafdfc2f3e2569a83e095b"
S = "bbaa1bf60da63cb802f2bd63be617fa308e81d09d8f51f5d4064c15ed1b96425"
N = 76252


def keyed(path, key):
    if not key or sha(path) != key:
        raise ValueError("unverified input")
    return read(path)


def lines(path, key):
    if sha(path) != key:
        raise ValueError("data no longer match")
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as f:
        for row in f:
            yield orjson.loads(row)


def originals():
    inputs = keyed(PUB / "draws.json", S)["inputs"]
    spec = keyed(PUB.parent / "character/preparation.json", inputs["training"])["files"]
    old = LOCAL.parent / "character"
    vocab = {s: i for i, s in enumerate(keyed(old / "letters.json", spec["letters.json"]))}
    known, dev = (
        {a["shape"] for a in lines(old / file, spec[file])}
        for file in ("training.jsonl.gz", "development.jsonl.gz")
    )
    drawings = keyed(PUB / "additional.json", inputs["supplement"])["files"]
    added = {r["shape"] for r in lines(LOCAL / "faces.jsonl.gz", drawings["faces.jsonl.gz"])}
    assert (len(vocab), len(known), len(dev), len(added)) == (24956, 488508, 9055, 117677)
    assert len(known | dev | added) == len(known) + len(dev) + len(added)
    return vocab, known, dev, added


def sources():
    st = read(PUB / "stust/inventory.json")
    for i, (p, q) in enumerate(
        zip(
            lines(LOCAL / "stust/inputs.jsonl.gz", st["source"]),
            lines(LOCAL / "stust/truth.jsonl.gz", st["key"]),
            strict=True,
        )
    ):
        assert p["i"] == i == q["i"]
        yield "stust", p["raw"], q["label"], str(q["writer"]), q["reason"]
    hc = read(PUB.parent / "transfer/preparation.json")
    for r in lines(LOCAL.parent / "transfer/records.jsonl.gz", hc["ledger"]):
        assert r["clean"] != any(r["flags"].values())
        yield r["corpus"], r["sha"], r["c"], str(r["hand"]), "retain" if r["clean"] else "excluded"
    temp = read(PUB.parents[1] / "heritage/inventory.json")["files"]
    for r in lines(LOCAL.parents[1] / "heritage/test.jsonl", temp["test.jsonl"]):
        yield "history", r["sha"], r["c"], r["source"], "retain"


def input_rows():
    test = keyed(PUB / "test-images.json", P)
    for d in test["pins"].values():
        assert all(sha(k) == v for k, v in d.items())
    bank = LOCAL / "test-images.u8"
    assert bank.stat().st_size == N * 48**2 and sha(bank) == test["tiles"]
    items = list(lines(LOCAL / "test-pixels.jsonl.gz", test["pixels"]))
    assert len(items) == N
    pixels = np.memmap(bank, dtype="u1", mode="r", shape=(N, 48, 48))
    vocab, prior, calibration, drawing = originals()
    fields = []
    for i, (x, p, source) in enumerate(zip(pixels, items, sources(), strict=True)):
        name, ref, char, writer, cause = source
        assert p["corpus"] == name and p["i"] == i and p["source"] == ref
        assert p["normalized"] == sha256(x.tobytes()).hexdigest()
        shape = None
        if x.any():
            b = np.packbits(cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA) >= 110)
            shape = blake2b(b, digest_size=16).hexdigest()
        assert p["shape"] == shape
        old = shape in prior
        new = shape in drawing
        eligible = cause == "retain"
        fields.append(
            dict(
                i=i,
                corpus=name,
                writer=writer,
                label=char,
                code=vocab.get(char, -1),
                empty=shape is None,
                source=ref,
                reason=cause,
                qualified=eligible,
                old=old,
                drawings=new,
                calibration=shape in calibration,
                clean=eligible and not old and not new,
                donor=p["exchange"],
            )
        )
    for corpus in D:
        index = [i for i, r in enumerate(fields) if r["corpus"] == corpus]
        for j, i in enumerate(index):
            for d in range(1, len(index)):
                k = index[(j + d) % len(index)]
                if items[i]["shape"] != items[k]["shape"]:
                    assert fields[i]["donor"] == k
                    break
            else:
                raise AssertionError("no donor")
    return fields, [v["normalized"] for v in items]


def replay(freeze, report):
    state = keyed(PUB / "freeze.json", freeze)
    assert state["pins"]["images"] == P and tuple(state["models"]) == MODELS
    assert report["freeze"] == freeze and report["selection"] == state["pins"]["decision"]
    assert report["packed"] == state["pins"]["compact"]
    opt = keyed(PUB / "option.json", state["pins"]["option"])
    assert report["packed"] == opt["outcome"]["optional"]
    selected = read(PUB / "selection.json")
    assert report["selection"] == selected["outcome"]["selected"]
    meta, hashes = input_rows()
    truth = np.asarray([r["code"] for r in meta])
    donors = np.asarray([r["donor"] for r in meta])
    best = np.full((N, len(MODELS)), -2, dtype="i4")
    accepted = np.zeros_like(best, dtype=bool)
    shortlist = np.zeros_like(accepted)
    for col, m in enumerate(MODELS):
        threshold = state["pins"]["thresholds"][m]
        source = selected["models"] if m in selected["models"] else opt["small"]
        assert threshold == source[m]["threshold"]
        scores = lines(LOCAL / (m + "-read.jsonl.gz"), state["models"][m]["file"])
        for i, (record, digest) in enumerate(zip(scores, hashes, strict=True)):
            assert record["i"] == i and record["code"] == digest
            top = record["top"]
            if meta[i]["empty"]:
                assert not top and record["empty"] and not record["accepted"]
                continue
            assert len(set(top)) == len(top) == 5 and min(top) >= 0 and max(top) < 24956
            p = record["probabilities"]
            assert len(p) == 5 and sum(p) <= 1 + 1e-12 and p == sorted(p, reverse=True) and min(p) >= 0
            conf = p[0] * (1.0 - record["group_probability"])
            assert abs(record["confidence"] - conf) < 1e-12
            keep = threshold is not None and record["style"] != 13 and conf >= threshold
            assert keep == record["accepted"] and not record["empty"]
            accepted[i, col] = keep
            shortlist[i, col] = truth[i] in top
            best[i, col] = top[0]
        print(m, flush=True)
    hit = best == truth[:, None]
    binary = dict(
        hit=hit,
        top5=shortlist,
        accepted=accepted,
        correct=accepted & hit,
        exchange=best[donors] == truth[:, None],
    )
    old = lines(LOCAL / "judgments.jsonl.gz", report["ledger"])
    for i, (a, b) in enumerate(zip(old, meta, strict=True)):
        orig = a.pop("values")
        assert a == b and tuple(orig) == MODELS
        for col, m in enumerate(MODELS):
            assert orig[m] == {k: bool(v[i, col]) for k, v in binary.items()}
    return meta, best, binary


def verify_report(ids, rows, values):
    allrows = [rows[i] for i in ids]
    out = {
        "n": len(ids),
        "eligible": sum(r["qualified"] for r in allrows),
        "vocabulary": sum(r["code"] >= 0 for r in allrows),
        "distinct": len({r["label"] for r in allrows}),
        "clusters": len({r["writer"] for r in allrows}),
        "empty": sum(r["empty"] for r in allrows),
        "old": sum(r["old"] for r in allrows),
        "additional": sum(r["drawings"] for r in allrows),
        "calibration": sum(r["calibration"] for r in allrows),
        "reasons": dict(Counter(r["reason"] for r in allrows)),
        "models": {},
    }
    for j, m in enumerate(MODELS):
        t = {k: int(z[ids, j].sum()) for k, z in values.items()}
        t["precision"] = t["correct"] / t["accepted"] if t["accepted"] else None
        out["models"][m] = t
    return out


def deltas(ids, selected, best, values):
    pairs = [
        ("faces_repeat", "faces", "repeat"),
        ("vision_faces", "vision", "faces"),
        ("selected_parent", selected, "parent"),
        ("selected_exchange", selected, None),
        ("refit_selected", "refit", selected),
        ("refit_dense", "refit", "dense"),
        ("refit_exchange", "refit", None),
        ("refit_direct", "refit", "direct"),
        ("dense_selected", "dense", selected),
        ("direct_selected", "direct", selected),
        ("vision_parent", "vision", "parent"),
        ("faces_parent", "faces", "parent"),
    ]
    rows = []
    summary = {}
    transitions = {}
    for name, a, b in pairs:
        i = MODELS.index(a)
        left = values["hit"][ids, i]
        right = values["hit"][ids, MODELS.index(b)] if b else values["exchange"][ids, i]
        diff = left.astype(np.int16) - right
        rows.append(diff)
        summary[name] = dict(
            wins=int(np.count_nonzero(diff == 1)),
            losses=int(np.count_nonzero(diff == -1)),
            delta=float(diff.sum()) / len(ids),
        )
        if b:
            stable = best[ids, i] == best[ids, MODELS.index(b)]
            transitions[name] = dict(
                same_right=int(np.count_nonzero(left & right)),
                same_wrong=int(np.count_nonzero(stable & ~left)),
                different_wrong=int(np.count_nonzero((~left) & (~right) & (~stable))),
            )
            assert sum(transitions[name].values()) + np.count_nonzero(diff) == len(ids)
    return np.column_stack(rows), summary, transitions


def intervals(keys, d, draws=10000, seed=841037):
    # Directly add integer numerators and denominators of sampled whole clusters.
    # Unlike the producer, never form a matrix of bootstrap multiplicities.
    distinct = {v: i for i, v in enumerate(sorted(set(keys)))}
    n = len(distinct)
    summaries = np.zeros((n, d.shape[1] + 1), dtype=np.int32)
    for key, q in zip(keys, d, strict=True):
        pos = distinct[key]
        summaries[pos, :-1] += q
        summaries[pos, -1] += 1
    rng = np.random.default_rng(seed)
    values = []
    for i in range(0, draws, 64):
        a = rng.integers(0, n, size=(min(draws - i, 64), n))
        total = summaries[a].sum(1, dtype=np.int64)
        values.extend(total[:, :-1] / total[:, [-1]])
    # Linear interpolation by hand, including panels with repeated endpoint values.
    endpoints = []
    values = np.sort(np.vstack(values), axis=0)
    for cent in (25, 975):
        lo, remain = divmod(cent * (draws - 1), 1000)
        endpoints.append(values[lo] + (values[lo + 1] - values[lo]) * (remain / 1000.0))
    return np.column_stack(endpoints)


def cohort(key, group, rows, best, values, selected):
    raw = [j for j, v in enumerate(rows) if v["corpus"] == key]
    ids = [j for j in raw if rows[j]["clean"]]
    assert group["all"] == verify_report(raw, rows, values)
    assert group["clean"] == verify_report(ids, rows, values)
    d, pairs, transitions = deltas(ids, selected, best, values)
    checking = ("label",) if key == "history" else ("label", "writer")
    observed = group["contrasts"]
    assert set(pairs) == set(observed)
    n_intervals = 0
    maximum = 0
    for axis in checking:
        output = intervals([rows[j][axis] for j in ids], d)
        for path, k in enumerate(pairs):
            original = observed[k].copy()
            b = np.array(original[axis])
            for c in checking:
                original.pop(c)
            assert pairs[k] == original
            n_intervals += 1
            maximum = max(maximum, float(abs(b - output[path]).max()))
            assert maximum < 1e-12
            if key != "history":
                assert (b[0] > 0) == (output[path][0] > 0)
                assert (b[0] > -0.015) == (output[path][0] > -0.015)
    if key != "history":

        def lower(m):
            return min(observed[m][k][0] for k in checking)

        assert group["decision"] == dict(
            added=lower("faces_repeat") > 0,
            knowledge=lower("vision_faces") > 0,
            selected=lower("selected_parent") > 0,
            retention=min(lower("refit_dense"), lower("refit_selected")) > -0.015,
        )
    else:
        assert group["decision"] is None
    if key == "stust":
        writers = sorted({rows[i]["writer"] for i in ids})
        assert len(writers) == 6
        for idx, (writer, record) in enumerate(zip(writers, group["by_id"], strict=True)):
            block = [i for i in ids if rows[i]["writer"] == writer]
            assert record == dict(
                cluster=idx + 1,
                n=len(block),
                hits=dict(zip(MODELS, map(int, values["hit"][block].sum(0)), strict=True)),
                paired=deltas(block, selected, best, values)[1],
            )
    # Additional descriptive breakdown by training class coverage. Repeated drawings
    # of one character count once in the class-equal mean, including unsupported labels.
    extra = {}
    for part, indices in [
        ("all", ids),
        ("covered", [j for j in ids if rows[j]["code"] >= 0]),
        ("outside", [j for j in ids if rows[j]["code"] < 0]),
    ]:
        if not indices:
            continue
        _, groups, counts = np.unique(
            [rows[j]["label"] for j in indices], return_inverse=True, return_counts=True
        )
        macro = {
            m: float((np.bincount(groups, weights=values["hit"][indices, col]) / counts).mean())
            for col, m in enumerate(MODELS)
        }
        extra[part] = dict(
            n=len(indices),
            characters=len(counts),
            equal_character=macro,
            accepted=dict(zip(MODELS, map(int, values["accepted"][indices].sum(0)), strict=True)),
        )
    print(key, len(ids), n_intervals, maximum, flush=True)
    return dict(
        n=len(ids), intervals=n_intervals, max_abs=maximum, transitions=transitions, breakdown=extra
    )


def verify(result, freeze):
    start = time.perf_counter()
    root = cpu()
    if not __debug__ or CHECK.exists():
        raise ValueError("need a new verified recount")
    reference = keyed(PUB / "result.json", result)
    assert reference["seed"] == 841037 and reference["draws"] == 10000
    assert sha("research/grade_stream_writing.py") == reference["program"]
    rows, best, values = replay(freeze, reference)
    details = {k: cohort(k, reference["sets"][k], rows, best, values, reference["selection"]) for k in D}
    assert sum(v["intervals"] for v in details.values()) == 84
    write(
        CHECK,
        dict(
            result=result,
            freeze=freeze,
            checker=sha(__file__),
            total=best.size,
            panels=details,
            cost=receipt(root, start),
        ),
    )
    print("reproduced", sha(CHECK))


if __name__ == "__main__":
    verify(*sys.argv[1:])
