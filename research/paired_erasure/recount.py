"""Recompute both primary contrasts from anonymous pattern counts. NumPy only."""

from argparse import ArgumentParser
from collections import Counter
from itertools import accumulate, product
from pathlib import Path
from hashlib import sha256
import json

import numpy as np


def four(bits):
    a, b, c, d = map(int, bits)
    return (b - a) + (c - d)


def check(stats):
    n = stats["pages"]
    grid = stats["crossed"]
    if sum(grid.values()) != n or any(
        not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in grid.values()
    ):
        raise ValueError("Bad counts")
    if n == 0:
        return {}
    codes = {"".join(v) for v in product("01", repeat=4)}
    patterns = [k.split() for k in sorted(grid)]
    if any(len(row) != 4 or not set(row) <= codes for row in patterns):
        raise ValueError("Malformed crossed patterns")
    # Sample individual indices, then compress draws to pattern frequencies.
    ends = np.asarray(list(accumulate(grid[k] for k in sorted(grid))))
    rng = np.random.Generator(np.random.PCG64(1200405))
    freq = np.zeros((10000, len(patterns)), dtype=np.int64)
    for t in range(len(freq)):
        picks = np.searchsorted(ends, rng.integers(n, size=n), side="right")
        freq[t] = np.bincount(picks, minlength=len(ends))
    totals = np.diff(np.r_[0, ends])
    output = {}
    for i, endpoint in enumerate(("visible", "correct")):
        pair = []
        for j, method in enumerate(("across", "address")):
            tokens = [v[2 * i + j] for v in patterns]
            counts = Counter()
            for token, m in zip(tokens, totals, strict=True):
                counts[token] += int(m)
            saved = stats[endpoint][method]
            matrix = [
                sum(num * int(k[x]) for k, num in counts.items()) for x in range(4)
            ]
            if counts != saved["pattern"] or matrix != sum(saved["counts"], []):
                raise ValueError("Incorrect individual pattern counts")
            pair.append(np.array(list(map(four, tokens)), dtype=np.int64))
        effects = np.array([*pair, pair[0] - pair[1]]).T
        ci = np.percentile((freq @ effects) / (2 * n), [2.5, 97.5], axis=0)
        mean = totals @ effects / (2 * n)
        result = {}
        for j, k in enumerate(("across", "address", "difference")):
            rec = stats[endpoint][k]
            if rec["value"] != mean[j] or rec["ci"] != ci[:, j].tolist():
                raise ValueError("Paired interval mismatch")
            result[k] = bool(ci[0, j] > 0)
        output[endpoint] = result
    return output


def main():
    cli = ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("sha256")
    args = cli.parse_args()
    raw = args.input.read_bytes()
    if sha256(raw).hexdigest() != args.sha256:
        raise ValueError("Incorrect release")
    r = json.loads(raw)
    if r["full"]["pages"] != 358 or r["seed"] != 1200405 or r["draws"] != 10000:
        raise ValueError("Unplanned study")
    full = check(r["full"])
    check(r["clean"])
    ok = all(v["across"] for v in full.values())
    computed = dict(
        specific=ok, added=ok and all(v["difference"] for v in full.values())
    )
    if computed != r["decision"]:
        raise ValueError("Wrong decision")
    print(json.dumps(computed))


if __name__ == "__main__":
    main()
