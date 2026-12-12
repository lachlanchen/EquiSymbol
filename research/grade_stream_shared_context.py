"""Authenticate two sealed contextual readers, then compare their paired success."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from radial.stream_contextual import Factors
from research import grade_stream_context as old
from research import fit_stream_shared_context as fit
from research.stream_context_material import read, write, paths, frames, sha, TARGET, D


def verify(split, pin):
    target = fit.FIT if split == "dev" else fit.FREEZE
    if not pin or sha(target) != pin:
        raise ValueError("Expected an external digest for the complete release")
    record = read(target)
    choices = read(fit.FIT)["weights"]
    auth = fit.PINS[fit.CERT] if split == "dev" else sha(fit.FIT)
    if (
        record["bindings"] != fit.binding()
        or record["parent"] != auth
        or sha(fit.raw(split)) != record["archive"]
        or record["source"] != fit.SOURCES[split]
    ):
        raise ValueError("Different source or predictions")
    inputs = list(frames(split, record["source"]))
    ratings = []
    labels = set(read(TARGET / "alphabet.json"))
    for index, ((x, j), row) in enumerate(zip(inputs, old.read_rows(fit.raw(split)), strict=True)):
        if row["ordinal"] != index or row["donor"] != j or j == index:
            raise ValueError("Wrong carrier or donor order")
        scores = {}
        for key, val in old.exchanges(x, inputs[j][0]).items():
            item = row[key]
            if item["wire"] != val.fingerprint:
                raise ValueError("Visible input drift")
            f = Factors(**item["factors"])
            s = np.asarray([f.vision, f.given_left, f.given_right])
            assert s.shape == (3, len(f.chars)) and np.isfinite(s).all()
            assert 8 <= len(set(f.chars)) == len(f.chars) <= 12
            assert set(f.chars) <= labels and f.next_char in f.chars
            assert (np.diff(s[0, :8]) <= 0).all()
            pred = {k: old.prediction(f, w) for k, w in choices.items()}
            decisions = {k: v[0] for k, v in pred.items()}
            assert old.arms(f, choices) == decisions
            assert item["decisions"] == (decisions if split == "test" else {})
            scores[key] = (f, decisions, pred)
        ratings.append(scores)
    assert len(ratings) == len(inputs) == record["rows"]
    for i, (_, j) in enumerate(inputs):
        for name, v, lang in (("other_text", i, j), ("other_image", j, i)):
            f = ratings[i][name][0]
            ref = ratings[v]["original"][0]
            assert f.chars[:8] == ref.chars[:8] and f.vision[:8] == ref.vision[:8]
            assert f.next_char == ratings[lang]["original"][0].next_char
    return inputs, ratings


def against_previous(rows, before):
    # The same cluster draws and the same estimator, with the original full score as comparator.
    joined = []
    for new, prior in zip(rows, before, strict=True):
        assert all(new[k] == prior[k] for k in ("letter", "book", "pieces"))
        assert new["success"]["visual"] == prior["success"]["visual"]
        joined.append(
            dict(letter=new["letter"], success={**new["success"], "causal": prior["success"]["full"]})
        )
    return old.pairs(joined)["causal"]


def run(pin):
    dest = fit.PUBLIC / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    # Check all decision streams on both splits before reading any original reference.
    inputs, rat = verify("test", pin)
    dev, devrat = verify("dev", sha(fit.FIT))
    prior = D / "test-scores.jsonl.gz"
    initial, oldrat = old.verify_blind("test", old.SEALED, prior)
    assert all(a == b for a, b in zip(inputs, initial, strict=True))
    for one, two in zip(rat, oldrat, strict=True):
        for k in one:
            new = one[k][0]
            previous = two[k][0]
            assert new.chars[:8] == previous.chars[:8]
            assert np.allclose(new.vision[:8], previous.vision[:8], rtol=0, atol=1e-5)
    for split in ("dev", "test"):
        s, _, key = paths(split)
        assert sha(key) == read(s)["references"]
    devrows = old.scores("dev", paths("dev")[2], dev, devrat)
    assert old.table(devrows)["correct"]["full"] == read(fit.FIT)["development"]["original.full"]
    gold = paths("test")[2]
    rows = old.scores("test", gold, inputs, rat)
    before = old.scores("test", gold, initial, oldrat)
    previous = read(old.P / "test-result.json")
    assert (
        old.table(before)["correct"] == previous["correct"]
        and old.pairs(before) == previous["contrasts"]
    )
    result = old.table(rows)
    result["development"] = old.table(devrows)
    result["types"] = len(Counter(r["letter"] for r in rows))
    result["groups"] = {
        k: {v: old.table([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
        for k in ("book", "pieces")
    }
    result["contrasts"] = comparisons = old.pairs(rows)
    result["prior"] = old.table(before)
    result["to_prior"] = change = against_previous(rows, before)
    result["qualified"] = (
        len(rows) == 636
        and result["correct"]["full"] >= 0.90 * len(rows)
        and all(comparisons[k]["interval"][0] > 0 for k in old.CONTROLS)
        and change["interval"][0] > -0.02
    )
    result["bindings"] = {
        str(k): sha(k)
        for k in (
            fit.FIT,
            fit.FREEZE,
            old.FIT,
            old.SEALED,
            prior,
            fit.raw("test"),
            fit.raw("dev"),
            gold,
            *fit.PINS,
            "research/grade_stream_context.py",
            Path(__file__).relative_to(Path.cwd()),
        )
    }
    write(dest, result)
    print(sha(dest), result["qualified"], result["correct"], change, comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    run(parser.parse_args().pin)
