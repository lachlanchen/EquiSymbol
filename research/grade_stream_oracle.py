"""Attach publisher readings only after verifying all fitted methods and image addresses."""

from __future__ import annotations
import os
import sys
import time
import numpy as np
from research import (
    stream_oracle_release as panel,
    stream_oracle_data as data,
    compile_stream_oracle as compiler,
)
from research.stream_legend import read, sha
from research.stream_oracle_fit import TAGS, LOCAL, PUBLIC, publish

RESULT = PUBLIC / "result.json"
DRAW = 10000
SEED = 20261214


def masks(rows):
    cat = np.asarray([r["category"] if r["category"] is not None else -1 for r in rows], np.int32)
    keep = np.array([r["eligible"] for r in rows], bool)
    one = np.array([r["literal"] is not None for r in rows], bool)
    known = np.array([r["training"] > 0 for r in rows], bool)
    supported = np.array([r["enrolled"] for r in rows], bool)
    tags = np.array([r["source"] for r in rows])
    if (known & ~one).any():
        raise ValueError("training without a reading")
    return (
        cat,
        dict(
            full=np.ones(len(rows), bool),
            enrolled=keep & supported,
            known=keep & known,
            strict=keep,
            all_names=one,
            unambiguous=keep & one,
            outside=keep & one & ~known,
            unlinked=keep & ~supported,
        ),
        tags,
    )


def cut(hits, confidence):
    # Include every tie at the proposed boundary.
    order = np.argsort(-confidence, kind="stable")
    values = confidence[order]
    correct = np.cumsum(hits[order], dtype=np.int64)
    last = np.diff(values, append=-1.0) != 0
    valid = np.flatnonzero(last & (100 * correct >= 95 * np.arange(1, len(order) + 1)))
    return float(values[valid[-1]]) if len(valid) else None


def groups(values, group):
    _, idx, weights = np.unique(group, return_inverse=True, return_counts=True)
    sums = np.bincount(idx, weights=values)
    return weights, sums


def compare(a, b, cat):
    # Recompute the ratio on each resampled set of publisher categories.
    if len(a) == 0:
        return None
    diff = a.astype(np.int32) - b.astype(np.int32)
    counts, total = groups(diff, cat)
    n = len(total)
    rng = np.random.default_rng(SEED)
    vals = np.empty(DRAW)
    for sl in panel.chunks(DRAW, 128):
        indices = rng.integers(n, size=(sl.stop - sl.start, n), dtype=np.int64)
        vals[sl] = total[indices].sum(1) / counts[indices].sum(1)
    return dict(
        images=len(a),
        categories=n,
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        delta=float(diff.mean()),
        equal_identity=float((total / counts).mean()),
        interval=np.quantile(vals, [0.025, 0.975]).tolist(),
    )


def count(exact, top, accepted, cat, mask, selective):
    n = int(mask.sum())
    if not n:
        return dict(total=0)
    size, h = groups(exact[mask], cat[mask])
    out = dict(
        total=n,
        categories=len(size),
        correct=int(exact[mask].sum()),
        top5=int(top[mask].sum()),
        accuracy=float(exact[mask].mean()),
        balanced=float((h / size).mean()),
    )
    if selective:
        valid = mask & accepted
        out.update(
            accepted=int(valid.sum()),
            correct_accepted=int((valid & exact).sum()),
            coverage=float(valid.sum() / n),
            precision=float(exact[valid].mean()) if valid.any() else None,
        )
    return out


def grade(split, anchors, slots, cuts):
    rows = list(data.records(split, panel.SOURCE))
    cat, scopes, origin = masks(rows)
    gold = np.asarray([r["literal"] or "" for r in rows])
    results = {}
    grades = {}
    private = {}
    for t in (*TAGS, "dice"):
        methods = {}
        with np.load(LOCAL / panel.bookname(split, t), allow_pickle=False) as x:
            for mode in panel.KEYS if t != "dice" else panel.KEYS[:2]:
                key = t + "." + mode
                ranked = x[mode + "_rank"]
                anonymous = mode in panel.KEYS[:2]
                selective = t != "dice"
                if anonymous:
                    hit = anchors["classes"][ranked] == cat[:, None]
                    main = "enrolled"
                    views = ["enrolled", "strict", "full", "outside", "known", "unlinked"]
                else:
                    hit = slots[ranked] == gold[:, None]
                    main = "known"
                    views = ["known", "unambiguous", "all_names", "outside"]
                exact = hit[:, 0]
                top = hit.any(1)
                grades[key] = exact
                accepted = np.zeros(len(exact), bool)
                if selective:
                    conf = x[mode + "_confidence"]
                    if split == "val":
                        use = scopes["enrolled" if anonymous else "unambiguous"]
                        cuts[key] = cut(exact[use], conf[use])
                    if cuts[key] is not None:
                        accepted = conf >= cuts[key]
                private[key + ".exact"] = exact
                private[key + ".accept"] = accepted
                if split == "unassigned":
                    if selective:
                        methods[mode] = dict(
                            assigned=int(accepted.sum()), images=len(cat), threshold=cuts[key]
                        )
                    continue

                def stats(mask):
                    return count(exact, top, accepted, cat, mask, selective)

                modes = {s: stats(scopes[s]) for s in views}
                modes["by_source"] = {
                    s: stats(scopes[main] & (origin == s)) for s in sorted(set(origin.tolist()))
                }
                if mode == "short":
                    a = scopes[main]
                    bound = x["certificate_margin"] > 1e-9
                    same = ranked[:, 0] == x["literal_rank"][:, 0]
                    if (bound & ~same).any():
                        raise ValueError("certificate failure")
                    modes["certified"] = {
                        "known": int((a & bound).sum()),
                        "all": int(bound.sum()),
                        "unchanged": int((a & same).sum()),
                        "unchanged_all": int(same.sum()),
                    }
                methods[mode] = modes
        results[t] = methods
    pair = {}
    if split != "unassigned":

        def difference(key, a, b, subset):
            keep = scopes[subset]
            pair[key] = compare(grades[a][keep], grades[b][keep], cat[keep])

        for i in (1, 2):
            for mode, scope in (
                ("five", "enrolled"),
                ("first", "enrolled"),
                ("literal", "known"),
                ("short", "known"),
                ("five", "outside"),
            ):
                difference(
                    f"supervision-{i}.{mode}.{scope}", f"guided-{i}.{mode}", f"native-{i}.{mode}", scope
                )
        for t in TAGS:
            difference(t + ".compression", t + ".short", t + ".literal", "known")
            difference(t + ".more", t + ".five", t + ".first", "enrolled")
            difference(t + ".overlap", t + ".five", "dice.five", "enrolled")
    dst = LOCAL / (split + "-judgments.npz")
    np.savez(dst, **private)
    return dict(arms=results, paired=pair, ledger=sha(dst))


def choose(val):
    return max(TAGS[:2], key=lambda t: val["arms"][t]["five"]["enrolled"]["accuracy"])


def verdict(results, chosen):
    pairs = results["test"]["paired"]
    test = results["test"]["arms"]
    supervised = all(
        pairs[f"supervision-{i}.five.enrolled"]["interval"][0] > 0
        and pairs[f"supervision-{i}.literal.known"]["interval"][0] > -0.01
        for i in (1, 2)
    )
    coding = read(compiler.RESULT)["reports"][chosen]
    compressed = (
        pairs[chosen + ".compression"]["interval"][0] > -0.01
        and coding["dense_bytes"] >= 10 * coding["fitted_bytes"]
    )
    selective = {
        m: test[chosen][m]["enrolled" if m in panel.KEYS[:2] else "unambiguous"]["precision"]
        for m in panel.KEYS
    }
    return dict(
        arm=chosen,
        visual_supervision=supervised,
        compressed_table=compressed,
        selective_precisions=selective,
        automatic_replacement=False,
    )


def main(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    os.umask(0o077)
    start = time.perf_counter()
    answers, a, m = panel.checked(pin)
    _, order = compiler.mapping()
    slots = np.asarray(read(data.PREVIOUS / "alphabet.json"))[order]
    cuts = {}
    v = grade("val", a, slots, cuts)
    choice = choose(v)
    print("validation choice", choice, flush=True)
    results = dict(val=v)
    for s in ("test", "unassigned"):
        results[s] = grade(s, a, slots, cuts)
    out = verdict(results, choice)
    publish(
        RESULT,
        dict(
            source=answers["source"],
            codes=answers["codes"],
            answers=pin,
            grade=sha("research/grade_stream_oracle.py"),
            seed=SEED,
            draws=DRAW,
            thresholds=cuts,
            scores=results,
            decision=out,
            elapsed=time.perf_counter() - start,
        ),
    )
    print(out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
