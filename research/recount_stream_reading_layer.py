"""Recount every raw held position, exact pieces, uncertainty and paired differences."""

from hashlib import sha256
from collections import Counter
from time import perf_counter
import sys
import numpy as np

from research.choose_stream_reading_layer import authenticate, COSTS
from research.prepare_stream_reading_layer import DEV, FILES, PUBLIC
from research.paint_stream_reading_layer import FOLDER, RECORD
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha, read

FILE = PUBLIC / "verification.json"
HERE = "research/recount_stream_reading_layer.py"
SEED = 928584


def bootstrap(bins, size=10000):
    rng = np.random.Generator(np.random.PCG64(SEED))
    out = []
    for _ in range(0, size, 100):
        ids = rng.integers(0, len(bins), size=(100, len(bins)))
        joint = bins[ids].sum(axis=1)
        out.append(joint[:, 0] / joint[:, 1])
    return dict(
        families=len(bins),
        difference=float(bins[:, 0].sum() / bins[:, 1].sum()),
        interval=np.quantile(np.concatenate(out), [0.025, 0.975]).tolist(),
    )


def subsets(alphabet, gold):
    stamps = {}
    old = set()
    for name in [*read(RECORD)["drawings"], DEV[0]]:
        with np.load(FOLDER / (name + ".npz"), allow_pickle=False) as c:
            ids = c["indices"]
            pix = c["pixels"]
        for addr, x in zip(ids, pix, strict=True):
            label = alphabet[int(addr)]
            digest = sha256(x[0].tobytes() + x[1].tobytes()).digest()
            if name == DEV[0]:
                stamps[int(addr)] = digest
            else:
                old.add((label, digest))
    multiplicity = Counter(stamps.values())

    def mask(values):
        return np.isin(gold, np.array(list(values), dtype=np.int64))

    visible = mask(stamps)
    aliases = mask(i for i, z in stamps.items() if multiplicity[z] > 1)
    overlap = mask(i for i, z in stamps.items() if (alphabet[i], z) in old)
    assert visible.sum() == 1737392 and overlap.sum() == 255022
    return dict(
        all=np.ones(len(gold), bool),
        supported=visible,
        aliases=aliases,
        shared_render=overlap,
        new_render=visible & ~overlap,
        spaces=gold == 32697,
        common_latin=(gold > 32697) & (gold < 32792),
        core=(gold < 32697) & visible,
        other=(gold >= 32792) & visible,
    )


def ledger(mask, mode):
    def total(k):
        return int(mask[k].sum())

    return {k: dict(n=total(k), correct=int((mode & mask[k]).sum())) for k in mask}


def transitions(m, baseline, cursor, groups):
    diff = m.astype(np.int64) - baseline
    count = cursor[1:] - cursor[:-1]
    change = np.diff(np.r_[0, diff.cumsum()][cursor])
    bins = np.column_stack((np.bincount(groups, weights=change), np.bincount(groups, weights=count)))
    return dict(gains=int((diff > 0).sum()), losses=int((diff < 0).sum()), **bootstrap(bins))


def main(pin):
    cg = cpu()
    t = perf_counter()
    if FILE.exists():
        raise FileExistsError(FILE)
    old = authenticate(pin)
    a = (FILES / "alphabet.txt").read_text()
    assert len(a) == 34840 and a.index(" ") == 32697
    gold = np.fromfile(FILES / "dev.u16", dtype="<u2")
    info = np.load(FILES / "dev.npy", allow_pickle=False)
    cursor = np.r_[0, info["n"].astype("i8").cumsum()]
    assert cursor[-1] == len(gold) == 1738284 and np.array_equal(cursor[:-1], info["offset"])
    _, groups = np.unique(info["family"], return_inverse=True)
    mask = subsets(a, gold)
    valid = mask["supported"]
    stats = {}
    flags = {}
    with np.load(COSTS, allow_pickle=False) as records:
        for mode, saved in old["scores"].items():
            x = records[mode + "_pred"]
            c = records[mode + "_confidence"]
            loss = records[mode + "_bits"]
            assert len(x) == len(gold) == len(c) == len(loss)
            assert np.all(x[~valid] == 65535) and np.all(x[valid] < len(a))
            assert np.all(c[~valid] == -1) and np.all(loss[~valid] == -1)
            assert np.all((c[valid] >= 0) & (c[valid] <= 1)) and np.isfinite(loss[valid]).all()
            equal = (gold == x) & valid
            flags[mode] = equal
            stat = ledger(mask, equal)
            complete = np.diff(np.r_[0, (~equal).cumsum()][cursor]) == 0
            possible = np.diff(np.r_[0, (~valid).cumsum()][cursor]) == 0
            assert (saved["correct"], saved["total"], saved["readable"]) == (
                equal.sum(),
                len(gold),
                valid.sum(),
            )
            assert (saved["pieces"], saved["complete"], saved["covered"]) == (
                len(info),
                complete.sum(),
                possible.sum(),
            )
            assert saved["collision"]["correct"] == stat["aliases"]["correct"]
            assert saved["space"]["correct"] == stat["spaces"]["correct"]
            assert saved["ascii_nonspace"]["correct"] == stat["common_latin"]["correct"]
            assert abs(saved["bits"] - loss[valid].astype("f8").mean()) < 1e-9
            assert sum(x["total"] for x in saved["confidence"]) == valid.sum()
            high = c >= 0.99
            ece = sum(abs(p["confidence"] - p["correct"]) for p in saved["confidence"]) / valid.sum()
            stats[mode] = dict(
                strata=stat,
                pieces=int(complete.sum()),
                coverage=int(possible.sum()),
                confidence_99=dict(n=int(high.sum()), wrong=int((high & ~equal).sum())),
                calibration=ece,
            )
            print(
                mode,
                stat["all"],
                stat["new_render"],
                stat["aliases"],
                stats[mode]["confidence_99"],
                flush=True,
            )
    good = {k: int(v.sum()) for k, v in flags.items()}
    preferred = "dense"
    for k in ("field", "mentor"):
        if (k == "field" or good[k] > good["field"]) and (good["dense"] - good[k]) <= len(gold) / 400:
            preferred = k
    assert preferred == old["decision"]["preference"]
    assert (good[preferred] > good["reference"]) == old["decision"]["exceeds_eye"]
    comparisons = {
        a + "-" + b: transitions(flags[a], flags[b], cursor, groups)
        for a, b in (
            ("field", "dense"),
            ("mentor", "field"),
            ("mentor", "dense"),
            ("field", "reference"),
            ("mentor", "reference"),
            ("dense", "reference"),
        )
    }
    out = dict(
        source=pin,
        script=sha(HERE),
        method="paired positions, resampling complete development families with replacement",
        seed=SEED,
        draws=10000,
        preferred=preferred,
        metrics=stats,
        comparisons=comparisons,
        cost=receipt(cg, t),
    )
    write(FILE, out)
    print(sha(FILE), preferred, out["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
