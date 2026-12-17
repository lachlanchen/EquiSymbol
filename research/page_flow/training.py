"""End-to-end agreement and first-request measurements on training pictures."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol import page_flow as f
from equisymbol.alphabet_lines import measure
from equisymbol.uncertain_page import image
from research.open_page import compare
from research.reading_time import stages
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

ROOT = Path("evidence/stream-v1/page-flow")
PRIVATE = Path(".local/stream-v1/page-flow")
TRIAL = ROOT / "training.json"
TRAIN = PRIVATE / "training.gz"
CODE = tuple(
    ["equisymbol/" + s for s in ("flow_planes.cpp", "flow_runs.cpp", "page_flow.py")]
    + ["research/reading_time/stages.py", "research/page_flow/training.py"]
)
PLAN = "4f02cee76b94fffabc8788f4a9e4d947c430fadd1f511acda57b300ce9dc0fa8"
base, reserve = compare.base, compare.reserve


def inputs(previous, stage, plan):
    if not __debug__ or plan != PLAN or sha(ROOT / "protocol.md") != PLAN or sha(stages.OUT) != stage:
        raise ValueError("Require the signed study and earlier timing")
    release, links = compare.authenticate(previous)
    earlier = read(stages.OUT)["bindings"]
    assert all(earlier[k] == v for k, v in links.items())
    assert earlier["measurement"] == sha(stages.__file__)
    return release, dict(
        previous=previous, stage=stage, plan=plan, original=links, code={k: sha(k) for k in CODE}
    )


def load(release, device):
    torch.cuda.reset_peak_memory_stats(device)
    prior, setup = compare.open_reader(release, device)
    t = perf_counter()
    flow = f.FlowReader(prior.language, capture=True)
    compare.sync(device)
    setup["extra_seconds"] = perf_counter() - t
    setup["added_files"] = sum(Path(s).stat().st_size for s in CODE[:3])
    setup["processor"] = flow.kernels_info
    setup["derived"] = [prior.aux_bytes, flow.aux_bytes]
    assert setup["derived"][0] == setup["derived"][1]
    assert base.hash_cells(flow.register) == release["register"]
    return dict(streamed=prior, flow=flow), setup


def key(r, raw, q):
    field, a, record, cost = compare.one(r, raw, q)
    assert record["error"] is None and a.field is field
    k = stages.key(a, a.spelling())
    assert k[-2:] == (record["spelling"], tuple(record["holes"]))
    return k[:2] + k[3:], k[2], cost


def check(r, raw, q):
    x = image(raw)
    y, a, route = f.unpack(raw)
    assert x.mode == y.mode == "L" and x.size == y.size and x.tobytes() == a.tobytes() == y.tobytes()
    old = measure(x)
    new, b = f.bands(a)
    assert np.array_equal(old.boxes, new.boxes) and np.array_equal(old.ink, new.ink)
    assert old.adjusted.tobytes() == new.adjusted.tobytes()
    hits = slow = 0
    for (i, grid), (j, v, fast) in zip(old.batches(), f.grids(new, b), strict=True):
        assert i == j and np.array_equal(grid, v)
        hits += len(v)
        slow += len(v) * int(not fast)
    obs = [s.observe(q, raw, controls=False) for s in r.values()]
    u, t = obs
    assert u.question == t.question
    assert torch.equal(u.head, t.head) and torch.equal(u.mean, t.mean)
    for k in ("boxes", "choices", "confidence"):
        assert np.array_equal(getattr(u.field, k), getattr(t.field, k))
    m = len(u.question)
    assert np.array_equal(u.expected[m:], t.expected[m:])
    diff = np.abs(u.expected - t.expected)
    assert np.allclose(u.expected, t.expected, rtol=1.3e-7, atol=2**-26)
    return dict(
        route=route,
        grid_lines=hits,
        ordinary_lines=slow,
        centers=len(t.field),
        max_error=float(diff.max()),
        changed_features=int(np.count_nonzero(diff)),
        source=sha256(raw).hexdigest(),
        question=sha256(q.encode()).hexdigest(),
    )


def metrics(times):
    return dict(ns=sum(times), mean_ns=sum(times) / len(times), median_ns=median(times), n=len(times))


def summarize(rows):
    result = {}
    for view in reserve.VIEWS:
        part = [r for r in rows if r["view"] == view]
        assert len(part) == 32
        m = {k: metrics([x[k]["ns"] for r in part for x in r["times"]]) for k in ("streamed", "flow")}
        result[view] = dict(
            **m,
            ratio=m["streamed"]["ns"] / m["flow"]["ns"],
            routes=dict(Counter(r["route"] for r in part)),
            **{
                k: sum(r[k] for r in part)
                for k in ("grid_lines", "ordinary_lines", "centers", "changed_features")
            },
            max_error=max(r["max_error"] for r in part),
            answer_score_error=max(r["score_error"] for r in part),
            agreements=sum(r["agreements"] for r in part),
        )
    return result


@torch.inference_mode()
def main(*pins):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if TRIAL.exists() or TRAIN.exists():
        raise FileExistsError(TRIAL)
    release, bindings = inputs(*pins)
    with base.train.job(0.68) as owner:
        assert owner.world == 1
        initial = base.train.energy(owner.gpus)
        readers, setup = load(release, owner.device)
        pages = list(stages.cases())
        assert len(pages) == 64
        reference = {}
        rows = {}
        for ident, raw, q in pages:
            meta = check(readers, raw, q)
            witness, score, _ = key(readers["streamed"], raw, q)
            reply, p, _ = key(readers["flow"], raw, q)
            reference[ident] = witness, score
            rows[ident] = dict(
                **meta,
                view=ident[0],
                index=ident[1],
                reply=sha256(repr(witness).encode()).hexdigest(),
                candidate=sha256(repr(reply).encode()).hexdigest(),
                agreements=int(reply == witness),
                score_error=abs(p - score),
                times=[],
            )
        print("verified", len(rows), flush=True)
        for trial in range(5):
            for ident, raw, q in pages[:: (-1 if trial % 2 else 1)]:
                expected, s = reference[ident]
                row = rows[ident]
                run = {}
                for name in list(readers)[:: (-1 if (ident[1] + trial) % 2 else 1)]:
                    value, p, run[name] = key(readers[name], raw, q)
                    if name == "streamed":
                        assert value == expected and p == s
                    else:
                        assert sha256(repr(value).encode()).hexdigest() == row["candidate"]
                        row["agreements"] += int(value == expected)
                        row["score_error"] = max(row["score_error"], abs(p - s))
                row["times"].append(run)
        end = base.train.energy(owner.gpus)
        results = summarize(list(rows.values()))
        admit = all(z["agreements"] == 192 and z["ratio"] > 1 for z in results.values())
        PRIVATE.mkdir(exist_ok=True, parents=True)
        stamp = save_rows(TRAIN, list(rows.values()))
        assert list(load_rows(TRAIN, stamp)) == list(rows.values())
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 1800
        write(
            TRIAL,
            dict(
                bindings=bindings,
                ledger=stamp,
                setup=setup,
                board=[initial, end],
                cost=cost,
                result=results,
                admitted=admit,
            ),
        )
        print("terminal", admit, sha(TRIAL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
