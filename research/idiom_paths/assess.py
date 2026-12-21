"""Open both answer files only after checking the complete source and prediction chain."""

from __future__ import annotations
from itertools import product
import sys
from tempfile import NamedTemporaryFile
import os
import csv
from io import StringIO

import numpy as np
import requests
from . import study as s, material as m, emit, seal
from .source import c, compare_blob

SEEDS = (1200444, 1200445)
FAMILIES = {
    "context": ("isolated", "exchange"),
    "method": ("filled", "centred_filled", "open", "centred_open", "paths"),
    "shape": ("permutation",),
}


def admit(pin):
    closed, b = s.read("seal", pin)
    output, k = s.read("emit", closed["emissions"])
    meta, g = s.read("material", closed["material"])
    if output["material"] != closed["material"] or closed["total"] != 4 * 20 * (
        23011 + 27704
    ):
        raise ValueError("Complete release required")
    if set(closed["audit"]) != set(output["files"]):
        raise ValueError("Partial output release")
    seal.release(meta, output)
    return meta, b | k | g


def decode(raw, ids):
    table = {}
    for mark, key in csv.reader(StringIO(raw.decode("utf-8-sig"))):
        if mark in table or len(key) != 1 or key not in "0123456789":
            raise ValueError("Not one official option")
        table[mark] = int(key)
    if len(table) != len(ids) or set(table) != set(ids):
        raise ValueError("Invalid answer keys")
    return np.array([table[k] for k in ids], np.uint8)


def open_keys(pin):
    meta, b = admit(pin)
    keys = {}
    source = c.read(s.A / "edition.json", s.EDITION)
    for split in s.SPLITS:
        name = split + "_answer.csv"
        path = s.W / name
        spec = source["files"][name]
        if not path.exists():
            url = "/".join(
                (source["source"], "resolve", source["commit"], source["folder"], name)
            )
            with requests.get(url, timeout=(10, 90)) as response:
                response.raise_for_status()
                body = response.content
            compare_blob(body, spec)
            with NamedTemporaryFile(dir=s.W) as tmp:
                tmp.write(body)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(tmp.name, path)
        keys[name] = compare_blob(path.read_bytes(), spec)
    return meta, b, keys


def by_group(sizes, values):
    return np.add.reduceat(values.astype(np.int32), np.cumsum(sizes) - sizes, axis=0)


def limits(sizes, records, seed, n=10000):
    """Same with-replacement draws across faces, methods, constraints and assignments."""
    rng = np.random.Generator(np.random.PCG64(seed))
    matrix = np.concatenate([sizes[:, None], records], 1).astype(np.float64)
    totals = []
    for i in range(0, n, 80):
        draw = rng.integers(len(sizes), size=(min(80, n - i), len(sizes)))
        mult = np.stack([np.bincount(r, minlength=len(sizes)) for r in draw])
        totals.append(mult.astype(np.float64) @ matrix)
    counts = np.concatenate(totals)
    estimates = records.sum(axis=0) / int(sizes.sum())
    a, b = np.quantile(counts[:, 1:] / counts[:, :1], [0.025, 0.975], axis=0)
    return np.stack([estimates, a, b], axis=1).tolist()


def distribute(sizes, correct):
    group = by_group(sizes, correct)
    return dict(
        blanks=len(correct),
        exact=int(correct.sum()),
        groups=len(sizes),
        complete=int((group == sizes).sum()),
    )


def gap(terms, n):
    a = (terms[:, :, :2].sum(-1) * np.array([1, -1])).sum(2)

    def summary(x):
        x = np.abs(x)
        return dict(
            options=int(x.size),
            mean=float(x.mean()),
            median=float(np.median(x)),
            p95=float(np.quantile(x, 0.95)),
            max=float(x.max()),
        )

    return dict(context=summary(a[:n]), alone=summary(a[n:]))


def readings(sheet, split, truth, seed):
    sizes = sheet["sizes"]
    n = len(truth)
    if truth.shape != (sum(sizes),) or truth.min() < 0 or truth.max() > 9:
        raise ValueError("Key range")
    offsets = np.r_[0, np.cumsum(sizes)]
    scores = {}
    correct = {}
    all_rows = {}
    paired = {}
    examples = {}
    clean = ~np.logical_or.reduceat(sheet["matches"].any((0, 1, 3)), offsets[:-1])
    kept = np.repeat(clean, sizes)
    # One clean subset for all comparisons. A hit on either typeface excludes a group.
    repeats = 0
    for z, w in zip(offsets[:-1], offsets[1:], strict=True):
        repeats += len(set(truth[z:w])) != w - z
    for f, tag in product(seal.LENSES, seal.READERS):
        name = f + "." + tag
        with np.load(
            emit.RESULTS / emit.name(split, f, tag), allow_pickle=False
        ) as handle:
            answers = handle["answers"]
            d = gap(handle["terms"], n)
        scopes = {}
        for i, policy in enumerate(seal.STRATEGIES):
            arms = {}
            for j, decision in enumerate(seal.DECODERS):
                hits = answers[:, i, j] == truth
                key = name + "." + policy + "." + decision
                correct[key] = hits
                all_rows[key] = by_group(sizes, hits)
                arms[decision] = dict(
                    full=distribute(sizes, hits),
                    screened=distribute(sizes[clean], hits[kept])
                    if kept.any()
                    else None,
                )
            scopes[policy] = arms
        scores[name] = dict(
            methods=scopes,
            discrepancy=d,
            index_totals=[int(a) for a in np.bincount(answers[:, 0, 0], minlength=10)],
            repeated_chosen_groups=int(
                sum(
                    len(set(answers[i:j, 0, 0])) != j - i
                    for i, j in zip(offsets[:-1], offsets[1:], strict=True)
                )
            ),
        )
    contrast = {}
    for f, j in product(seal.LENSES, seal.DECODERS):
        ref = f + ".meaning.bridge." + j
        for other in (*seal.STRATEGIES[1:], "permutation"):
            alt = (
                f
                + (
                    ".permutation.bridge."
                    if other == "permutation"
                    else ".meaning." + other + "."
                )
                + j
            )
            left, right = correct[ref], correct[alt]
            key = f + "." + j + "." + other
            contrast[key] = all_rows[ref] - all_rows[alt]
            paired[key] = dict(
                gains=int((left & ~right).sum()),
                losses=int((right & ~left).sum()),
                both=int((left & right).sum()),
                neither=int((~left & ~right).sum()),
            )
            if j == "independent":
                for mask, title in ((left & ~right, "gain"), (right & ~left, "loss")):
                    examples[key + "." + title] = (
                        None
                        if not mask.any()
                        else c.digest(str(sheet["ids"][np.argmax(mask)]))
                    )
    matrix = np.stack([*all_rows.values(), *contrast.values()], axis=1)
    ci = limits(sizes, matrix, seed)
    if kept.any():
        clean_ci = limits(sizes[clean], matrix[clean], seed)
    else:
        clean_ci = [None] * len(ci)
    for i, k in enumerate(all_rows):
        f, tag, policy, j = k.split(".")
        row = scores[f + "." + tag]["methods"][policy][j]
        row["ci"] = ci[i]
        row["screened_ci"] = clean_ci[i]
    for i, k in enumerate(contrast, start=len(all_rows)):
        paired[k].update(ci=ci[i], screened_ci=clean_ci[i])
    eligible = {
        f: int(
            (sheet["y"][index, np.repeat(np.arange(len(sizes)), sizes), truth] > 0)
            .all(-1)
            .sum()
        )
        for index, f in enumerate(seal.LENSES)
    }
    return dict(
        groups=len(sizes),
        blanks=n,
        methods=scores,
        paired=paired,
        screened_groups=int(clean.sum()),
        screened=int(kept.sum()),
        seed=seed,
        repeated_gold_groups=int(repeats),
        gold_totals=[int(a) for a in np.bincount(truth, minlength=10)],
        known_correct_options=eligible,
        examples_sha256=c.digest(str(sorted(examples.items()))),
    )


def main(pin):
    t = s.begin("assess")
    meta, b, keys = open_keys(pin)
    b |= s.bind(s.R / "assess.py")
    report = {}
    for split, seed in zip(s.SPLITS, SEEDS, strict=True):
        sheet = m.dataset(meta, split)
        name = split + "_answer.csv"
        truth = decode(
            c.check(s.W / name, keys[name]).read_bytes(), sheet["ids"].tolist()
        )
        report[split] = readings(sheet, split, truth, seed)
        print(
            split,
            report[split]["methods"]["sans.meaning"]["methods"]["bridge"][
                "independent"
            ],
            flush=True,
        )
    tests = {
        claim: all(
            report[split]["paired"][f + ".independent." + arm]["ci"][1] > 0
            for split, f, arm in product(s.SPLITS, seal.LENSES, others)
        )
        for claim, others in FAMILIES.items()
    }
    admit(pin)
    s.save(
        "assess",
        t,
        b,
        seal=pin,
        keys=keys,
        reports=report,
        gates=tests,
        checks=FAMILIES,
        methods=seal.STRATEGIES,
        decoders=seal.DECODERS,
        faces=seal.LENSES,
        readers=seal.READERS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
