"""Seal the two retrieval choices before opening any evidence addresses."""

import sys
from time import perf_counter as now
import numpy as np
from equisymbol.document_eye import spread as pair
from . import encode, study as u
from .study import c

STAGE = "rank"
ORDERS = "orders.gz"


def inputs(pin):
    run = u.read("vectors", pin)
    plan = u.read("reservation", run["reservation"])
    return run, plan, u.roster(plan), encode.prior(plan, run["previous"])


def compare(frame, group, arrays):
    t = now()
    finder = pair.Search(frame)
    started = now()
    out = []
    for j, question in enumerate(group["questions"]):
        a = {}
        for mode in u.ENCODERS:
            vector = arrays[mode][j]
            p = now()
            ranks = pair.pair_of_ranks(frame, vector)
            r = now()
            choice = finder.best(vector)
            end = now()
            a[mode] = dict(
                two=list(ranks), pair=choice.record(), top_s=r - p, search_s=end - r
            )
        out.append(
            dict(
                row=question["row"],
                group=group["group"],
                query=question["ink"],
                order=a,
            )
        )
    return out, started - t


def exhaustive(frame, vectors, queries):
    # Independent all-pairs comparison with exact integer cross products.
    # Reconstruct squared norms from differences, using no primary matrix.
    raw = frame.vectors.astype(np.float64)
    count = raw.shape[0]
    left, right = np.triu_indices(count, 1)
    z = np.round(raw * 16384).astype(np.int64)
    size = np.sum(z * z, axis=1)
    nz = size[left] + size[right]
    fp = np.sum(raw * raw, axis=1)
    real = fp[left] + fp[right] + 2 * (raw @ raw.T)[left, right]
    # Take integer dot products in modest blocks so a long PDF does not
    # require an (all pairs, 2048) workspace.
    lengths = np.empty_like(nz)
    for i in range(0, len(left), 512):
        cut = slice(i, i + 512)
        delta = z[left[cut]] - z[right[cut]]
        lengths[cut] = 2 * nz[cut] - np.sum(delta * delta, axis=1)
    assert np.all(lengths >= 0)
    for j, q in enumerate(queries):
        for k in u.ENCODERS:
            a = q["order"][k]
            v = vectors[k][j]
            score = raw @ v.astype("d")
            order = sorted(range(count), key=lambda i: -score[i])
            assert a["two"] == [i + 1 for i in order[:2]]
            dot = z @ np.round(v.astype("d") * 16384).astype(np.int64)
            sums = dot[left] + dot[right]
            n = den = idx = None
            ties = 0
            for i, (x, y) in enumerate(
                zip(sums.tolist(), lengths.tolist(), strict=True)
            ):
                if y == 0:
                    assert x == 0
                    continue
                val = x * abs(x)
                diff = 1 if n is None else val * den - n * y
                if diff > 0:
                    n, den, idx, ties = val, y, i, 1
                elif diff == 0:
                    ties += 1
            check = a["pair"]
            assert (n, den, ties) == (
                int(check["numerator"]),
                check["denominator"],
                check["ties"],
            )
            assert check["numbers"] == [int(left[idx]) + 1, int(right[idx]) + 1]
            assert check["zero_sums"] == int((lengths == 0).sum()) and check[
                "pairs"
            ] == len(left)
            signed = sums * np.abs(sums)
            assert check["final_bin"] == int(
                np.sum(signed[lengths > 0] // lengths[lengths > 0] == n // den)
            )
            # Raw unrounded comparator. Resolve tiny sums by direct evaluation.
            if np.any(real <= 1e-10):
                for i in np.flatnonzero(real <= 1e-10):
                    combined = raw[left[i]] + raw[right[i]]
                    real[i] = combined @ combined
            values = np.full(len(left), -np.inf)
            np.divide(
                score[left] + score[right], np.sqrt(real), out=values, where=real > 0
            )
            m = np.argmax(values)
            a["unrounded"] = [int(left[m]) + 1, int(right[m]) + 1]


def main(pin):
    tick, bind = u.begin(
        STAGE,
        u.R / "rank.py",
        u.R / "encode.py",
        u.path("reservation"),
        u.path("vectors"),
        u.S / "spread.py",
        u.S / "routes.py",
    )
    run, plan, groups, previous = inputs(pin)
    cases = []
    start = now()
    build = verify = 0.0
    for group in groups:
        frame, arrays, _ = encode.validate(group, run, previous)
        queries, cost = compare(frame, group, arrays)
        build += cost
        t = now()
        exhaustive(frame, arrays, queries)
        verify += now() - t
        cases.extend(queries)
    assert len(cases) == plan["questions"]
    summary = {}
    for k in u.ENCODERS:
        items = [r["order"][k] for r in cases]
        summary[k] = dict(
            queries=len(items),
            same_top2=sum(sorted(a["two"]) == a["pair"]["numbers"] for a in items),
            unrounded_different=sum(
                a["unrounded"] != a["pair"]["numbers"] for a in items
            ),
            ties=sum(a["pair"]["ties"] > 1 for a in items),
            comparisons=sum(a["pair"]["pairs"] for a in items),
            screened=sum(a["pair"]["final_bin"] for a in items),
            top_s=sum(a["top_s"] for a in items),
            search_s=sum(a["search_s"] for a in items),
        )
    files = {ORDERS: c.rows(u.W / ORDERS, cases)}
    u.publish(
        STAGE,
        tick,
        bind,
        vectors=pin,
        reservation=run["reservation"],
        files=files,
        summary=summary,
        build_s=build,
        verify_s=verify,
        elapsed_s=now() - start,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
