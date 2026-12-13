"""Seal both complete answer sets with development-only threshold learning."""

from __future__ import annotations
import sys
import math
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
from fractions import Fraction

import numpy as np
import torch

from radial import stream_concordance as net
from radial.stream_folio_search import scores_for_page, exact_addresses
from research import stream_concordance_sources as src
from research import train_stream_concordance as train
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_writing_draws import gpu, resources

FIT = "952fbe098b72cbee4ea06e4708622a6f792bcf8f9d42faca6d6b9f9af0b58cbc"
FREEZE = src.PUB / "freeze.json"
CAL = src.PUB / "calibration.json"
BOUND = (
    "radial/stream_folio_search.py",
    "research/emit_stream_concordance.py",
    "research/stream_exam_kit.py",
)
PARTS = ("dev", "test")


def fingerprint(seq):
    h = sha256(b"folio/1")
    for digest in seq:
        h.update(bytes.fromhex(digest))
    return h.hexdigest()


def check(pin):
    if not __debug__ or pin != FIT:
        raise ValueError("Expected fit SHA")
    info = train.checked(pin)
    return info, dict(fit=FIT, code={f: sha(f) for f in BOUND})


def load_inputs(part):
    z = src.check(part, train.SOURCE)
    items = {i["id"]: i for i in src.records(part, z, "inputs")}
    queries = src.records(part, z, "queries")
    assert len(items) == z["counts"]["pages"] and len(queries) == z["counts"]["cases"]
    for i in items.values():
        assert i["hash"] == fingerprint(i["pixels"]) and len(i["images"]) == len(i["pixels"])
    for i, q in enumerate(queries):
        assert q["id"] == i and q["page"] != q["donor"]
        assert q["other"] == (
            None if q["location"] is None else items[q["donor"]]["images"][q["location"]]
        )
    return z, items, queries


def threshold(records):
    """Sweep closed upper bounds (weakest true position) and open lower bounds."""
    totals = Counter()
    weights = Counter()
    for kind, gold, scores in records:
        totals[kind] += 1
        if scores is None or None in gold:
            continue
        assert len(set(gold)) == len(gold)
        hit = np.zeros(len(scores), bool)
        hit[gold] = True
        hi = float(scores[hit].min()) if gold else math.inf
        lo = float(scores[~hit].max()) if (~hit).any() else -math.inf
        if lo < hi:
            weights[(hi, kind)] += 1
            weights[(lo, kind)] -= 1
    assert set(totals) == set(src.KINDS)
    unit = math.lcm(*totals.values())
    events = Counter()
    for (s, kind), v in weights.items():
        events[s] += v * (unit // totals[kind])
    winner = math.inf
    best = score = events[math.inf]
    for val in sorted((v for v in events if math.isfinite(v)), reverse=True):
        score += events[val]
        if score > best:
            winner, best = val, score
    return dict(rule=None if winner == math.inf else winner, utility=best, scale=3 * unit)


def calibrate(keys, values):
    operating = {}
    for mode in src.MODES:

        def stream(a):
            for i, k in enumerate(keys):
                v = values[i, mode]
                assert k["id"] == i
                yield k["relation"], k["ordered"], v[a] if v is not None else None

        curves = {k: threshold(stream(k)) for k in net.SCORED}
        totals = Counter(k["relation"] for k in keys)
        scale = curves[net.SCORED[0]]["scale"]

        def constant(force):
            n = Counter()
            for i, k in enumerate(keys):
                v = values[i, mode]
                if v is None:
                    continue
                ids = exact_addresses(v, force, {})
                if ids == k["ordered"]:
                    n[k["relation"]] += 1
            y = sum(Fraction(n[k], 3 * totals[k]) for k in totals) * scale
            assert y.denominator == 1
            return dict(rule=force, utility=int(y), scale=scale)

        curves.update({k: constant(k) for k in ("empty", "one")})

        def best(candidates):
            return max(candidates, key=lambda k: curves[k]["utility"])

        operating[mode] = dict(
            fixed=best(net.FIXED),
            learned=best(net.LEARNED),
            thresholds={k: curves[k]["rule"] for k in net.SCORED},
            dev=curves,
        )
    return operating


def scores(part, info, views, models, opt, device):
    cfg, items, queries = info
    x, y = train.embeddings(opt, views, device)
    groups = defaultdict(list)
    bank = {}
    for q in queries:
        for mode in src.MODES:
            address = (q["id"], mode)
            bank[address] = None
            if q[mode] is not None:
                groups[q["page"]].append((address, q[mode]))
    path = src.file(part, "scores.f32")
    with path.open("xb") as fp:
        for page, cases in groups.items():
            pos = items[page]["images"]
            output = scores_for_page(x, y, pos, [c for _, c in cases], models, opt[2])
            for j, (addr, _) in enumerate(cases):
                bank[addr] = {m: s[j] for m, s in output.items()}
        for v in bank.values():
            if v is not None:
                np.stack([v[m] for m in net.SCORED]).astype("<f4").tofile(fp)
    return bank, dict(
        file=sha(path),
        n=len(bank),
        available=sum(v is not None for v in bank.values()),
        values=path.stat().st_size // 4,
    )


def read_scores(part, info, b):
    _, items, queries = info
    path = src.file(part, "scores.f32")
    assert sha(path) == b["file"]
    raw = np.memmap(path, dtype="<f4", mode="r")
    assert np.isfinite(raw).all() and len(raw) == b["values"]
    cursor = 0
    ans = {}
    for q in queries:
        n = len(items[q["page"]]["images"])
        for mode in src.MODES:
            v = None
            if q[mode] is not None:
                v = {}
                for k in net.SCORED:
                    v[k] = raw[cursor : cursor + n]
                    cursor += n
            ans[q["id"], mode] = v
    assert (
        cursor == len(raw)
        and len(ans) == b["n"]
        and sum(v is not None for v in ans.values()) == b["available"]
    )
    return ans


def outputs(banks, info, cfg):
    _, items, queries = info
    for q in queries:
        target = items[q["page"]]
        for mode in src.MODES:
            s = banks[q["id"], mode]
            arms = {}
            for name in net.MEASURES:
                if s is None:
                    arms[name] = None
                    continue
                ans = exact_addresses(s, name, cfg[mode]["thresholds"])
                assert sorted(set(ans)) == ans
                digest = fingerprint(target["pixels"][j] for j in ans)
                arms[name] = dict(positions=ans, pixels=digest)
            yield dict(id=q["id"], mode=mode, page=target["hash"], answers=arms)


def released(pin):
    if not __debug__ or not pin or pin != sha(FREEZE):
        raise ValueError("Need terminal emission SHA")
    r = read(FREEZE)
    assert r["bindings"] == check(FIT)[1] and sha(CAL) == r["calibration"]
    cal = read(CAL)
    assert cal["bindings"] == r["bindings"]
    assert set(r["cases"]) == set(PARTS)
    both = {}
    for part in PARTS:
        info = load_inputs(part)
        bound = r["cases"][part]
        matrix = read_scores(part, info, bound)
        rows = list(load_rows(src.file(part, "emissions.jsonl.gz"), bound["output"]))
        assert rows == list(outputs(matrix, info, cal["policy"]))
        both[part] = info, rows
    return r, cal, both


def main(pin):
    if CAL.exists() or FREEZE.exists():
        raise ValueError("New comparisons only")
    start = perf_counter()
    with gpu() as (run, cg):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        r, bindings = check(pin)
        opt = train.optics(run.device)
        nets = {m: net.Matcher.load(m, p, r["weights"][m], run.device) for m, p in train.ASSET.items()}
        receipts = {}
        for part in PARTS:
            t = perf_counter()
            info = load_inputs(part)
            banks, b = scores(part, info, src.bank(part, info[0]), nets, opt, run.device)
            if part == "dev":
                policy = calibrate(src.records(part, info[0], "keys"), banks)
                write(CAL, dict(policy=policy, bindings=bindings, dev_scores=b["file"]))
                seal = sha(CAL)
                print("Operating points", seal, flush=True)
            assert seal == sha(CAL)
            path = src.file(part, "emissions.jsonl.gz")
            b["output"] = save_rows(path, outputs(banks, info, policy))
            b["seconds"] = perf_counter() - t
            receipts[part] = b
            print(part, b, flush=True)
        assert bindings == check(pin)[1] and sha(CAL) == seal
        assert perf_counter() - start < 5400
        write(
            FREEZE,
            dict(
                bindings=bindings, calibration=seal, cases=receipts, resources=resources(run, cg, start)
            ),
        )
        released(sha(FREEZE))
        print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
