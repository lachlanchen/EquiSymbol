"""Separate pixel and group reduction, with direct original option-key joins."""

import csv
import sys
from zipfile import ZipFile
from functools import lru_cache
import numpy as np
from radial.stream_folio import Folio
from research.idiom_paths import emit as previous
from . import study as s, free as e, seal, choices as opt
from .free import c, held


def bootstrap(sizes, indicators, published, seed, n=10000):
    names = list(indicators)
    lengths = np.arange(len(sizes))
    by = np.repeat(lengths, sizes)
    mat = np.stack([sizes] + [np.bincount(by, v) for v in indicators.values()], axis=1)
    assert len(sizes) == len(mat)
    rng = np.random.Generator(np.random.PCG64(seed))
    bins = []
    for i in range(0, n, 128):
        pick = rng.integers(0, len(sizes), (min(n - i, 128), len(sizes)))
        # Direct sums over the sampled rows, as a check on multiplying by
        # a matrix of multiplicities. Counts are integer or quarter integer.
        sample = mat[pick].sum(1)
        bins.append(sample[:, 1:] / sample[:, :1])
    bounds = np.percentile(np.concatenate(bins), [2.5, 97.5], axis=0)
    result = np.row_stack([mat[:, 1:].sum(0) / sizes.sum(), bounds])
    assert set(published) == set(names)
    drift = float(np.max(np.abs(result.T - np.asarray([published[k] for k in names]))))
    if drift > 1e-12:
        raise ValueError("Sampling discrepancy")
    return drift


def reader(z):
    @lru_cache(None)
    def load(addr):
        raw = z.read(addr.decode() + ".png")
        if c.digest(raw) != addr.decode():
            raise ValueError("Digest mismatch")
        obj = Folio.read(raw)
        cells = tuple(a.digest for a in obj.cells)
        if len(cells) != 4:
            raise ValueError("Not four marks")
        return cells

    return load


def codes(split, material, prior):
    file = split + "_answer.csv"
    with c.check(s.old.W / file, prior["keys"][file]).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        pairs = list(csv.reader(stream))
    keys = dict(pairs)
    assert len(keys) == len(pairs) == len(material["ids"])
    return [int(keys[a]) for a in material["ids"]]


def compare(row, split, f, material, choice, seed):
    face = s.FACES[f]
    path = e.name(split, f)
    fields = material["address_" + face]
    with np.load(e.ROOT / path, allow_pickle=False) as saved:
        free = saved["pixels"]
        script = saved["spelling"]
    with np.load(opt.ROOT / path, allow_pickle=False) as menu:
        offered = menu["scores"].argmax(2)
    with np.load(
        previous.RESULTS / previous.name(split, face, "meaning"), allow_pickle=False
    ) as bridge:
        reference = bridge["scores"][:, :, 0].argmax(1)
        assert np.array_equal(reference, bridge["answers"][:, 0, 0])
    n = len(choice)
    sizes = material["sizes"]
    starts = np.r_[0, sizes.cumsum()]
    valid = np.empty((n, 6), bool)
    agree = np.empty((n, 6), int)
    letters = np.empty((n, 6), bool)
    with ZipFile(held.FIELDS / (face + ".zip")) as expected, ZipFile(
        e.ROOT / "ink.zip"
    ) as produced:
        requested = reader(expected)
        issued = reader(produced)
        bank = {requested(v) for v in set(fields.ravel().tolist())}
        for group in range(len(sizes)):
            a, b = starts[group : group + 2]
            for k in range(a, b):
                slot = choice[k]
                addr = fields[group, slot]
                entry = requested(addr)
                assert entry in bank
                text = material["phrases"][group, slot]
                donor = k + 1 if k + 1 < b else a
                replies = free[k].tolist() + [free[donor, 3]]
                spellings = script[k].tolist() + [script[donor, 3]]
                for j, label in enumerate(replies):
                    actual = issued(label)
                    same = sum(
                        left == right for left, right in zip(entry, actual, strict=True)
                    )
                    agree[k, j] = same
                    valid[k, j] = same == 4
                    letters[k, j] = spellings[j] == text
                    assert bool(label == addr) == (same == 4)
        unique = issued.cache_info().currsize
    labels = ("letters", "table", "binding", "mixture", "original", "exchanged")
    assert set(row["free"]) == set(labels)
    for j, name in enumerate(labels):
        summary = row["free"][name]
        all_ = summary["all"]
        assert (all_["n"], all_["hits"], all_["positions"], all_["spelled"]) == (
            n,
            valid[:, j].sum(),
            agree[:, j].sum(),
            letters[:, j].sum(),
        )
        assert (
            summary["complete"]
            == np.logical_and.reduceat(valid[:, j], starts[:-1]).sum()
        )
    prompt = np.column_stack((offered, reference)) == np.asarray(choice)[:, None]
    for j, name in enumerate((*labels[:4], "bridge")):
        rep = row["offered"][name]
        assert (
            rep["exact"] == prompt[:, j].sum()
            and rep["complete"]
            == np.logical_and.reduceat(prompt[:, j], starts[:-1]).sum()
        )
    sequences = {}
    for ia, ib in ((3, 0), (3, 5), (3, 2), (3, 1), (2, 1), (3, 4)):
        k = labels[ia] + "_" + labels[ib]
        sequences[k] = valid[:, ia].astype(int) - valid[:, ib].astype(int)
        sequences[k + "_letters"] = (agree[:, ia] - agree[:, ib]) / 4
    sequences["choice"] = prompt[:, 3].astype(int) - prompt[:, -1].astype(int)
    for move, table in row["moves"].items():
        assert table["gains"] == np.sum(sequences[move] == 1) and table[
            "losses"
        ] == np.sum(sequences[move] == -1)
    delta = bootstrap(sizes, sequences, row["limits"], seed)
    return dict(
        questions=n,
        images=unique,
        letter_comparisons=4 * valid.size,
        independent_choices=prompt.size,
        intervals=len(sequences),
        max_error=delta,
    )


def gates(results, model):
    table = [r["limits"] for r in results.values()]
    assert len(table) == 4
    return dict(
        joint=all(
            x["mixture_letters"][1] > 0
            and x["mixture_exchanged"][1] > 0
            and x["mixture_letters_letters"][0] >= 0
            for x in table
        ),
        portable=model["parameters"]["table"] > model["parameters"]["binding"]
        and all(x["binding_table"][1] > -0.02 for x in table),
        open_path=all(x["mixture_binding"][1] > 0 for x in table),
        multiple_choice=all(x["choice"][1] > 0 for x in table),
    )


def main(pin):
    start = s.begin("recount")
    published, b = s.load("result", pin)
    _, parent, (m, _, fit, prior) = seal.admit(published["seal"])
    assert parent.items() <= b.items()
    b |= s.bind(s.D / "recount.py")
    report = {}
    for split, seed in [("dev", 1200446), ("out", 1200447)]:
        sheet = held.dataset(m, split)
        choice = codes(split, sheet, prior)
        for f in range(2):
            key = split + "_" + s.FACES[f]
            report[key] = compare(
                published["tables"][key], split, f, sheet, choice, seed
            )
            print(key, report[key], flush=True)
    checks = gates(published["tables"], fit)
    assert checks == published["gates"]
    seal.admit(published["seal"])
    s.finish("recount", start, b, result=pin, replay=report, gates=checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
