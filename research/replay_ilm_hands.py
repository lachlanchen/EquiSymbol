"""Independent host matrix products, including the maximizing index on every row."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from research import compare_ilm_hands as compare, prepare_ilm_hands as data
from research import grade_ilm_hands as grade
from research.stream_legend import read, write, sha

HOME = data.PUB / "checks"
PRIVATE = data.HOME / "checks"
BATCH = 384


def product(query, bank, top, scores):
    """Preserve CUDA positions. Count every different CPU maximum and the observed drift."""
    if query.dtype != np.float32 or bank.dtype != np.float32 or not len(query) or len(bank) < 5:
        raise ValueError("Invalid table")
    assert top.shape == scores.shape == (len(query), 5)
    # Store one transposition, rather than transferring a strided bank per batch.
    keys = bank.T.copy(order="C")
    worst = 0.0
    max_margin = 0.0
    equal = 0
    differences = []
    outside = 0
    density = 0
    n = len(query)
    begin = perf_counter()
    full = []
    for i in range(0, n, BATCH):
        q = query[i : i + BATCH]
        assert np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)) < 1.0e-5
        z = q @ keys
        saved = top[i : i + len(q)]
        v = scores[i : i + len(q)]
        held = np.take_along_axis(z, saved, axis=1)
        assert np.isfinite(z).all()
        limit = float(np.max(np.abs(held - v)))
        worst = max(worst, limit)
        chosen = z.argmax(1).astype("<i4")
        r = np.arange(len(q))
        changed = chosen != saved[:, 0]
        if changed.any():
            gap = (z[r, chosen] - held[:, 0])[changed].max()
            max_margin = max(max_margin, float(gap))
            differences.extend((i + np.flatnonzero(changed)).tolist())
        equal += int(((z == z[r, chosen][:, None]).sum(axis=1) > 1).sum())
        # The highest CPU value outside the original set of five:
        z[r[:, None], saved] = -np.inf
        limit_gap = z.max(1) - held.min(1)
        outside += int((limit_gap > 0).sum())
        max_margin = max(max_margin, float(limit_gap.max()))
        full.append(chosen)
        density += z.size
        if (i // BATCH + 1) % 40 == 0:
            print(i + len(q), n, f"{perf_counter()-begin:.1f}", flush=True)
    assert max(worst, max_margin) < 5e-5
    best = np.concatenate(full)
    return best, dict(
        n=n,
        comparisons=density,
        winner_changes=len(differences),
        ties=equal,
        incorrect_five_order=outside,
        largest_reversal=max_margin,
        max_saved_score_drift=worst,
        cpu_positions=sha256(best.tobytes()).hexdigest(),
        seconds=perf_counter() - begin,
    )


def main(pin, arm):
    t = perf_counter()
    root = data.cpu()
    if not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("Expected sealed assessment")
    report = read(grade.RESULT)
    assert report["program"] == sha(Path(grade.__file__)) and sha(grade.LEDGER) == report["ledger"]
    f = compare.authenticate(report["freeze"])
    assert arm in f["receipts"]
    home = HOME / (arm + ".json")
    chosen = PRIVATE / (arm + ".npz")
    if home.exists() or chosen.exists():
        raise FileExistsError(home)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    picks = {}
    results = {}
    for name in compare.banks(arm):

        def array(key):
            return compare.arrays(arm, key)

        bank = array(name)
        q = array("queries_unshifted" if name == "uncentered" else "queries")
        assert bank.shape[0] == data.N and q.shape[0] == f["active"]
        assert np.max(np.abs(np.linalg.norm(bank, axis=1) - 1.0)) < 1.0e-5
        print(arm, name, q.shape, bank.shape, flush=True)
        picks[name], results[name] = product(
            q, bank, array(name + "_positions"), array(name + "_scores")
        )
        del bank, q
    np.savez_compressed(chosen, **picks)
    cost = data.receipt(root, t)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"] and sha(grade.RESULT) == pin
    write(
        home,
        dict(
            arm=arm,
            grade=pin,
            program=sha(Path(__file__)),
            reports=results,
            positions=sha(chosen),
            cost=cost,
        ),
    )
    print(sha(home), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
