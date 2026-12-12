"""Use the original blinded ledger only after all selective decisions are fixed."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
import time
import numpy as np

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_readability import unlabelled
from radial.stream_tape import Joint
from research.fit_stream_readability import (
    FIT,
    OUT,
    SEAL,
    LOCAL,
    LAYER,
    TEST,
    PROGRAM,
    costs,
    admission,
    authenticate,
    images,
    archive,
    apply,
    summarize,
)
from research.stream_heritage import roster, PUBLIC, TARGET
from research.stream_legend import read, write, sha, ASSETS


def matched_rank(scores, admitted, n):
    ids = np.flatnonzero(admitted)
    if not 0 <= n <= len(ids):
        raise ValueError("Cannot match more labels than available")
    order = ids[np.argsort(-scores[ids], kind="stable")]
    result = np.zeros_like(admitted)
    result[order[:n]] = True
    return result


def interval(groups, advantages, seed=20261231, draws=10000):
    """All occurrences of a character stay together. Counts can be signed.

    Combining categories with equal total advantage before drawing from the
    multinomial is exactly the empirical group bootstrap for this statistic.
    """
    types, j = np.unique(groups, return_inverse=True)
    d = np.bincount(j, weights=advantages).astype(np.int64)
    vals, freq = np.unique(d, return_counts=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    bootstrap = rng.multinomial(len(types), freq / len(types), size=draws) @ vals
    return dict(
        characters=len(types),
        gains=int(np.sum(advantages > 0)),
        losses=int(np.sum(advantages < 0)),
        delta=int(d.sum()),
        bounds=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        seed=seed,
        draws=draws,
    )


def meets(counts, baseline):
    return (
        counts["precision"] is not None
        and counts["correct"] * 10 >= 7 * baseline["correct"]
        and 100 * counts["correct"] >= 93 * counts["accepted"]
        and counts["false_unseen"] * 100 <= 15 * counts["unseen"]
    )


def decision(groups, accept, valid, stable, confidence, learned, right, unseen, sources):
    if any(
        np.shape(v) != np.shape(groups)
        for v in (accept, *valid.values(), stable, confidence, learned, right, unseen, sources)
    ):
        raise ValueError("Different source rosters")
    old = accept
    if np.any(valid["learned"] & ~(old & stable)) or np.any(valid["probability"] & ~old):
        raise ValueError("Acceptance ceiling exceeded")
    n = int(valid["learned"].sum())
    threshold = matched_rank(confidence, old, n)
    original_counts = summarize(old, right, unseen)
    existing = {"original": old, **valid, "probability_at_learned_coverage": threshold}
    total = {}
    for name, mask in existing.items():
        total[name] = summarize(mask, right, unseen)
        total[name].update(
            retained=total[name]["correct"] / max(1, original_counts["correct"]),
            coverage=total[name]["accepted"] / len(mask),
            by_source={
                s: summarize(mask[sources == s], right[sources == s], unseen[sources == s])
                for s in sorted(set(sources))
            },
        )
    diff = (valid["learned"].astype(int) - threshold.astype(int)) * right
    test = interval(groups, diff)
    ok = {mode: meets(total[mode], original_counts) for mode in valid}
    choice = (
        "learned"
        if ok["learned"] and (not ok["probability"] or test["bounds"][0] > 0)
        else "probability"
        if ok["probability"]
        else None
    )
    return dict(methods=total, paired_counts=test, qualified=ok, choice=choice)


def transport(rows, valid, right, unseen):
    """Replay every source through two codebooks and a metadata-free PNG."""
    spell = Spellings(Tiles.load())
    code = StreamCodec.load(ASSETS / "bytes.json")
    channels = dict(native=Joint(Alphabet.native(spell, code)), qwen=Joint(Alphabet.qwen(spell)))
    events = Counter()
    examples = {}
    digest = sha256()
    for i, ((k, picture), d) in enumerate(zip(images("test"), rows, strict=True)):
        if k != d["source"]:
            raise ValueError("Drawing order changed")
        f = unlabelled(picture)
        framed = f.framed(1)
        visible = Folio.read(framed)
        if (
            visible.fingerprint != f.fingerprint
            or visible.cells[0].rgba != picture.convert("RGBA").tobytes()
        ):
            raise ValueError("Picture changed in a round trip")
        digest.update(bytes.fromhex(k))
        digest.update(bytes.fromhex(f.fingerprint))
        for name, ch in channels.items():
            receipt, meta = ch.transfer(f)
            digest.update(bytes.fromhex(meta["words"]))
            if len(receipt.cells) != 1 or receipt.cells.cells[0].rgba != f.cells[0].rgba:
                raise ValueError("Different transported drawing")
            events[name + "_raw" if len(receipt.objects) else name + "_canonical"] += 1
        events["all"] += 1
        events["png"] += 1
        for name, mask in valid.items():
            accepted = bool(mask[i])
            events[name + "_fixed_ink_only"] += int(not accepted)
            if (not right[i] and accepted) or (right[i] and not accepted and d["accept"]):
                category = (
                    "missed_correct" if right[i] else ("read_unseen" if unseen[i] else "read_wrong")
                )
                examples.setdefault(
                    name + "/" + category,
                    dict(ordinal=i, sha256=k, image=f.fingerprint, png=sha256(framed).hexdigest()),
                )
        if i % 2500 == 0:
            print("transfer", i, flush=True)
    return dict(
        digest=digest.hexdigest(),
        counts=dict(events),
        first=examples,
        vocabularies={k: v.vocab for k, v in channels.items()},
    )


def main(pin):
    t = time.perf_counter()
    admission()
    result = OUT / "result.json"
    if result.exists():
        raise FileExistsError(result)
    closed = read(SEAL)
    if (
        sha(SEAL) != pin
        or sha(LOCAL) != closed["ledger"]
        or authenticate("test") != closed["bindings"]
        or sha(FIT) != closed["fit"]
        or sha(LAYER) != read(FIT)["weights"]
    ):
        raise ValueError("Mismatched output archive")
    inputs = authenticate("test", True)
    ledger = read(PUBLIC / "test.json")
    n = ledger["history"]["n"]
    with np.load(LOCAL, allow_pickle=False) as f:
        frozen = {k: f[k] for k in f.files}
    if any(len(v) != n for v in frozen.values()):
        raise ValueError("Incomplete releases")
    raw = archive("test", "raw", n)
    graded = archive("test", "grades", n)
    train = set(r["c"] for r in roster("fit"))
    labels = read(TARGET / "alphabet.json")
    scalars = []
    for i, (g, r, original) in enumerate(zip(graded, raw, roster("test"), strict=True)):
        if (
            g["source"] != original["sha"]
            or frozen["source"][i] != g["source"]
            or not all(g[k] == v for k, v in r.items())
            or g["target"] != original["c"]
            or g["accept"] != frozen["original"][i]
            or (g["target"] in train) != g["known"]
            or (r["labels"][0] == g["target"]) != g["correct"]
            or frozen["confidence"][i] != r["confidence"]
            or (labels[int(frozen["proposals"][i])] == r["labels"][0]) != frozen["stable"][i]
        ):
            raise ValueError(f"Mismatch at drawing {i}")
        scalars.append(g["target"])
    correct = np.array([r["correct"] for r in graded])
    unknown = np.array([not r["known"] for r in graded])
    valid = {"learned": frozen["keep"], "probability": frozen["direct"]}
    spec = read(LAYER)
    for name, col in [("learned", "learned"), ("probability", "confidence")]:
        values = frozen[col]
        allow = frozen["original"] & (frozen["stable"] if name == "learned" else True)
        if not np.isfinite(values).all() or not np.array_equal(
            valid[name], apply(values, allow, spec["cuts"][name])
        ):
            raise ValueError("Changed decision rule")
    outcome = decision(
        np.array(scalars),
        frozen["original"],
        valid,
        frozen["stable"],
        frozen["confidence"],
        frozen["learned"],
        correct,
        unknown,
        np.array([r["tag"] for r in graded]),
    )
    baseline = outcome["methods"]["original"]
    if (
        baseline["accepted"] != ledger["history"]["routed"]
        or baseline["correct"] != ledger["history"]["routed_correct"]
        or baseline["false_unseen"] != ledger["support"]["unseen"]["routed"]
    ):
        raise ValueError("Original counts changed")
    preserved = transport(graded, valid, correct, unknown)
    if sha(SEAL) != pin or sha(LOCAL) != closed["ledger"] or inputs != authenticate("test", True):
        raise ValueError("Results changed")
    write(
        result,
        dict(
            **outcome,
            preservation=preserved,
            input=TEST,
            freeze=pin,
            bindings=inputs,
            costs=costs(t),
            assembly=sha(PROGRAM),
            score=sha(__file__),
        ),
    )
    print(sha(result), outcome["choice"], outcome["paired_counts"], preserved["counts"])


if __name__ == "__main__":
    main(sys.argv[1])
