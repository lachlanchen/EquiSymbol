"""Partition scalar reader mistakes without a new forward pass or any answer data."""

from collections import Counter
from time import perf_counter
import sys

import numpy as np

from research import measure_stream_scalar as dev
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

HERE = "research/trace_stream_scalar.py"
OUT = dev.fit.PUBLIC / "ambiguity.json"
OLD = dev.old
TRAIN = dev.fit.FILES


def bins(freq):
    return {
        "0": freq == 0,
        "1-9": (freq > 0) & (freq < 10),
        "10-99": (freq >= 10) & (freq < 100),
        "100-999": (freq >= 100) & (freq < 1000),
        "1000+": freq >= 1000,
    }


def top(gold, pred, bad, n=20):
    keys = Counter(zip(gold[bad].tolist(), pred[bad].tolist(), strict=True))
    return [[f"{a:04X}", f"{b:04X}", k] for (a, b), k in keys.most_common(n)]


def inspect():
    alphabet = (TRAIN / "alphabet.txt").read_text()
    assert len(alphabet) == len(set(alphabet)) == dev.fit.N
    tr = np.memmap(TRAIN / "fit.u16", mode="r", dtype="<u2")
    freq = np.zeros(65536, dtype=np.int64)
    for k in range(0, len(tr), 2**20):
        freq += np.bincount(tr[k : k + 2**20], minlength=len(freq))
    assert freq.sum() == len(tr) and not freq[len(alphabet) : OLD.UNK].any()
    y = np.fromfile(TRAIN / "dev.u16", dtype="<u2")
    mask = np.fromfile(dev.REPLIES / "visible.bool", dtype=bool)
    with np.load(OLD.COSTS, allow_pickle=False) as npz:
        previous = npz["field_pred"]
    assert np.array_equal(mask, previous != OLD.UNK)
    truth = np.zeros(len(freq), dtype=np.int64)
    truth[: len(alphabet)] = list(map(ord, alphabet))
    known = y != OLD.UNK
    u = truth[y]
    assert not (mask & ~known).any()
    alias = OLD.alias_groups()[y] & mask
    z = np.fromfile(dev.REPLIES / "digits.u8", dtype=np.uint8).reshape(-1, 3).astype(np.int64)
    compact = z @ [6144, 64, 1]
    pred = compact + 2048 * (compact >= 55296)
    assert np.all(z < (181, 96, 64)) and pred.shape == u.shape
    inv = np.zeros(0x110000, bool)
    inv[truth[: len(alphabet)]] = True
    unseen = ~inv[pred]
    hit = (pred == u) & known
    field = (previous == y) & mask
    gapless = u - 2048 * (u >= 57344)
    want = np.stack((gapless // 6144, gapless // 64 % 96, gapless % 64), axis=-1)
    hamming = np.sum(want != z, axis=-1)
    assert np.all(hit == (known & (hamming == 0)))

    def counts(m):
        return dict(
            total=int(m.sum()),
            scalar=int(hit[m].sum()),
            field=int(field[m].sum()),
            gain=int((hit[m] & ~field[m]).sum()),
            loss=int((~hit[m] & field[m]).sum()),
            unseen_prediction=int(unseen[m].sum()),
            digit_mistakes=(want[m] != z[m]).sum(axis=0).tolist(),
            errors_by_digits=np.bincount(hamming[m], minlength=4).tolist()[1:],
        )

    where = dict(
        covered=known,
        without_signal=known & ~mask,
        visible=mask,
        alias=alias,
        distinct=mask & ~alias,
        listed=mask & ~alias & ~unseen,
        outside=mask & ~alias & unseen,
        ascii=mask & ~alias & (u < 128),
        han=mask & ~alias & (u >= 19968) & (u <= 40959),
    )
    freq_rows = bins(freq[y])
    ftypes = bins(freq[: len(alphabet)])
    summary = {k: counts(m) for k, m in where.items()}
    by_freq = {
        k: dict(
            types=int(ftypes[k].sum()),
            visible_distinct=counts(m & where["distinct"]),
            visible=counts(m & mask),
        )
        for k, m in freq_rows.items()
    }
    assert (
        sum(row["visible_distinct"]["total"] for row in by_freq.values()) == summary["distinct"]["total"]
    )
    return dict(
        passage_cells=int(len(tr)),
        missing_label=int((~known).sum()),
        supervised_alone=dev.fit.ALONE * 30081,
        summary=summary,
        frequencies=by_freq,
        most_losses_hex=top(u, pred, field & ~hit & ~alias),
        most_gains_hex=top(u, truth[previous], hit & ~field & mask & ~alias),
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists() or sha(dev.OUT) != pin:
        raise ValueError("Use original development receipt")
    meta = read(dev.OUT)
    assert sha(dev.HERE) == meta["script"] and all(
        sha(dev.REPLIES / k) == v for k, v in meta["files"].items()
    )
    dev.fit.verify(meta["fit"])
    OLD.authenticate(meta["old"])
    record = inspect()
    for k in ("covered", "visible", "alias"):
        stats = record["summary"][k]
        assert stats["total"] == meta["groups"][k]["scalar"]["n"]
        for method in ("scalar", "field"):
            assert stats[method] == meta["groups"][k][method]["exact"]
    write(OUT, record | dict(development=pin, script=sha(HERE), cost=receipt(root, start)))
    print(sha(OUT), record["summary"]["distinct"])


if __name__ == "__main__":
    main(*sys.argv[1:])
