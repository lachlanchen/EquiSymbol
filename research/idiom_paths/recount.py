"""Independent count of complete groups, exact choices and paired confidence limits."""

from __future__ import annotations
from itertools import product
import sys
import numpy as np
from . import study as s, material as m, emit, assess, seal
from .source import c


def independent_counts(sizes, approved, keys, decisions):
    boundaries = np.cumsum(np.r_[0, sizes])
    mask = np.array([not row.any() for row in np.split(approved, boundaries[1:-1])])
    out = {}
    for title, answer in decisions.items():
        ns = (answer == keys).astype(np.int64)
        sums = np.r_[0, ns.cumsum()]
        histogram = np.diff(sums[boundaries])
        out[title] = histogram
    return mask, out


def infer(sizes, values, seed):
    rng = np.random.default_rng(seed)
    x = np.column_stack([sizes, *values]).astype(np.float64)
    counts = []
    for _ in range(100):
        sample = rng.choice(len(sizes), size=(100, len(sizes)), replace=True)
        combined = (sample + len(sizes) * np.arange(100)[:, None]).ravel()
        freq = np.bincount(combined, minlength=100 * len(sizes)).reshape(100, -1)
        counts.append(freq @ x)
    dist = np.concatenate(counts)
    lo, hi = np.percentile(dist[:, 1:] / dist[:, :1], [2.5, 97.5], axis=0)
    return np.column_stack([x[:, 1:].sum(0) / sum(sizes), lo, hi])


def run_split(experiment, sheet, split, seed):
    published = experiment["reports"][split]
    label = split + "_answer.csv"
    text = c.check(s.W / label, experiment["keys"][label]).read_text(
        encoding="utf-8-sig"
    )
    pairs = [v.strip().split(",") for v in text.splitlines()]
    labels = {k: int(v) for k, v in pairs}
    addresses = []
    counts = []
    for group in m.sources(split):
        row = [k for fragment in group["content"] for k in m.MASK.findall(fragment)]
        counts.append(len(row))
        addresses.extend(row)
    assert addresses == sheet["ids"].tolist()
    assert len(labels) == len(pairs) == len(addresses)
    sizes = np.array(counts)
    assert np.array_equal(sizes, sheet["sizes"])
    truth = np.asarray([labels[k] for k in addresses])
    decisions = {}
    for face, variant in product(("sans", "serif"), ("meaning", "permutation")):
        file = emit.RESULTS / emit.name(split, face, variant)
        with np.load(file, allow_pickle=False) as a:
            choices = a["answers"]
            matrix = a["scores"]
            assert np.array_equal(
                choices[:, :, 0], np.argsort(-matrix, kind="stable", axis=1)[:, 0, :]
            )
            for r, decoder in enumerate(("independent", "distinct")):
                for j, policy in enumerate(seal.STRATEGIES):
                    decisions[face, variant, decoder, policy] = choices[:, j, r]
    allowed, tables = independent_counts(
        sizes, sheet["matches"].any((0, 1)), truth, decisions
    )
    assert published["screened_groups"] == int(allowed.sum())
    assert published["screened"] == int(sizes[allowed].sum())
    assert len(truth) == published["blanks"]
    assert len(sizes) == published["groups"]
    rows = list(tables.values())
    summaries = []
    restricted = []
    for (face, variant, decoder, policy), right in tables.items():
        q = published["methods"][face + "." + variant]["methods"][policy][decoder]
        for selection, group in [
            (np.ones(len(sizes), bool), "full"),
            (allowed, "screened"),
        ]:
            if selection.any():
                assert q[group] == dict(
                    exact=int(right[selection].sum()),
                    groups=int(selection.sum()),
                    complete=int((sizes[selection] == right[selection]).sum()),
                    blanks=int(sizes[selection].sum()),
                )
        summaries.append(q["ci"])
        restricted.append(q["screened_ci"])
    for key, agreement in published["paired"].items():
        face, decoder, name = key.split(".")
        u = (face, "meaning", decoder, "bridge")
        v = (
            (face, "permutation", decoder, "bridge")
            if name == "permutation"
            else (face, "meaning", decoder, name)
        )
        transitions = np.bincount(
            2 * (decisions[u] == truth) + (decisions[v] == truth), minlength=4
        )
        assert transitions.tolist() == [
            agreement[k] for k in ("neither", "losses", "gains", "both")
        ]
        rows.append(tables[u] - tables[v])
        summaries.append(agreement["ci"])
        restricted.append(agreement["screened_ci"])
    measured = infer(sizes, rows, seed)
    largest = np.max(np.abs(measured - np.array(summaries)))
    total = len(rows)
    if allowed.any():
        held = infer(sizes[allowed], [q[allowed] for q in rows], seed)
        largest = max(largest, np.max(np.abs(held - np.array(restricted))))
        total += len(rows)
    assert largest <= 1e-12
    return dict(
        choices=len(decisions) * len(truth),
        intervals=total,
        transition_tables=len(published["paired"]),
        largest_absolute_error=float(largest),
    )


def main(pin):
    t = s.begin("recount")
    experimental, b = s.read("assess", pin)
    meta, k = assess.admit(experimental["seal"])
    b |= k | s.bind(s.R / "recount.py")
    report = {}
    for i, split in enumerate(("dev", "out")):
        sheet = m.dataset(meta, split)
        report[split] = run_split(experimental, sheet, split, 1200444 + i)
    gates = {}
    for name, modes in (
        ("context", ("isolated", "exchange")),
        ("method", ("filled", "open", "centred_open", "centred_filled", "paths")),
        ("shape", ("permutation",)),
    ):
        least = min(
            row["paired"][face + ".independent." + arm]["ci"][1]
            for row in experimental["reports"].values()
            for face in ("sans", "serif")
            for arm in modes
        )
        gates[name] = least > 0.0
    if gates != experimental["gates"]:
        raise ValueError("Decision mismatch")
    assess.admit(experimental["seal"])
    s.save("recount", t, b, assessment=pin, reports=report, gates=gates)


if __name__ == "__main__":
    main(*sys.argv[1:])
