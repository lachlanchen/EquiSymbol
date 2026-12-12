"""Read references only after checking a full original and exchange release."""

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path

import numpy as np
from radial.stream_folio import Glyph
from radial.stream_contextual import Factors
from research.stream_context_material import (
    D,
    P,
    G,
    TARGET,
    read,
    write,
    sha,
    paths,
    frames,
    joint,
    original,
    file_rows,
)
from research.fit_stream_context import (
    FIT,
    SEALED,
    checked,
    read_rows,
    exchanges,
    arms,
)

MODES = ("visual", "prefix", "causal", "full", "other_text", "other_image", "union", "alphabet", "top8")
CONTROLS = ("visual", "prefix", "other_text", "other_image")
SEED = 615930


def prediction(f, weights):
    a, b = weights
    x = np.array(f.vision) + a * np.array(f.given_left) + b * np.array(f.given_right)
    j = int(x.argmax())
    return f.chars[j], float(x[j] - np.logaddexp.reduce(x))


def verify_blind(split, receipt, raw):
    record = read(receipt)
    if checked() != record["bindings"] or sha(raw) != record["archive"]:
        raise ValueError("Changed prediction source")
    choices = read(FIT)["weights"]
    inputs = list(frames(split, record["source"]))
    labels = read(TARGET / "alphabet.json")
    ratings = []
    for index, ((x, j), r) in enumerate(zip(inputs, read_rows(raw), strict=True)):
        if r["ordinal"] != index or r["donor"] != j or j == index:
            raise ValueError("Unexpected exchange")
        q = {}
        for k, val in exchanges(x, inputs[j][0]).items():
            metadata = r[k]
            assert metadata["wire"] == val.fingerprint
            factors = Factors(**metadata["factors"])
            scores = np.array((factors.vision, factors.given_left, factors.given_right))
            assert (
                8 <= len(factors.chars) <= 12
                and len(set(factors.chars)) == len(factors.chars)
                and scores.shape == (3, len(factors.chars))
                and np.isfinite(scores).all()
            )
            assert set(factors.chars) <= set(labels) and factors.next_char in factors.chars
            assert sorted(factors.vision[:8], reverse=True) == list(factors.vision[:8])
            decisions = arms(factors, choices)
            if split == "test":
                assert decisions == metadata["decisions"]
            probs = {h: prediction(factors, w) for h, w in choices.items()}
            assert decisions == {h: c[0] for h, c in probs.items()}
            q[k] = (factors, decisions, probs)
        ratings.append(q)
    if len(ratings) != record["rows"]:
        raise ValueError("Incomplete observations")
    for i, (_, j) in enumerate(inputs):
        for k, vision, language in (("other_text", i, j), ("other_image", j, i)):
            donor = ratings[i][k][0]
            ref = ratings[vision]["original"][0]
            assert donor.chars[:8] == ref.chars[:8] and donor.vision[:8] == ref.vision[:8]
            assert donor.next_char == ratings[language]["original"][0].next_char
    return inputs, ratings


def scores(split, key, inputs, ratings):
    table = read(key)
    layer, codec = joint()
    letters = set(read(TARGET / "alphabet.json"))
    rows, data = file_rows(G, split)
    result = []
    with (TARGET / (split + ".bits")).open("rb") as bank:
        for obs, (x, donor), r in zip(table, inputs, ratings, strict=True):
            source = rows[obs["ordinal"]]
            char = obs["head"]
            assert table[donor]["head"] != char
            i, n = obs["range"]
            assert int(source["position"]) == i and int(source["size"]) == n
            assert bytes(source["key"]).hex() == obs["key"]
            s = codec.decode(data[i + 1 : i + n - 1].tolist())
            j = obs["position"]
            w = s[j - 24 : j + 5]
            shape = obs["drawing"]
            assert w == obs["window"] and w[24] == char == shape["c"] and w.count(char) == 1
            assert x.cells[24] == Glyph.from_image(original(bank, shape))
            visible = layer.transfer(x)[0]
            assert visible.cells.project() == w[:24] + "\ufffc" + w[25:] and visible.objects == (
                (24, 0),
            )
            f, c, p = r["original"]
            obs_arms = dict(
                visual=f.chars[0],
                prefix=f.next_char,
                other_text=r["other_text"][1]["full"],
                other_image=r["other_image"][1]["full"],
                **c,
            )
            result.append(
                dict(
                    letter=char,
                    book=shape["source"],
                    pieces=obs["bpe"],
                    success=dict(
                        alphabet=char in letters,
                        union=char in f.chars,
                        top8=char in f.chars[:8],
                        **{k: v == char for k, v in obs_arms.items()},
                    ),
                    confidence=math.exp(p["full"][1]),
                    text_changes=c["full"] != obs_arms["other_text"],
                    image_changes=c["full"] != obs_arms["other_image"],
                )
            )
    return result


def table(rows):
    return dict(
        n=len(rows),
        correct={k: sum(x["success"][k] for x in rows) for k in MODES},
        responses_changed={k: sum(z[k] for z in rows) for k in ("text_changes", "image_changes")},
    )


def pairs(rows):
    # Paired count contrasts. Each draw samples modern-character clusters.
    roster = sorted(set(r["letter"] for r in rows))
    pos = {c: i for i, c in enumerate(roster)}
    group = np.array([pos[r["letter"]] for r in rows])
    contrasts = (*CONTROLS, "causal")
    a = np.array([[z["success"][k] for k in contrasts] for z in rows], dtype="i4")
    b = np.array([z["success"]["full"] for z in rows], dtype="i4")
    diff = b[:, None] - a
    counts = np.bincount(group)
    totals = np.array([np.bincount(group, weights=x) for x in diff.T]).T
    rng = np.random.Generator(np.random.PCG64(SEED))
    rates = []
    for _ in range(100):
        idx = rng.integers(len(counts), size=(100, len(counts)))
        rates.append(totals[idx].sum(axis=1) / counts[idx].sum(axis=1, keepdims=True))
    limits = np.quantile(np.concatenate(rates), [0.025, 0.975], axis=0)
    return {
        k: dict(
            delta=float(diff[:, i].mean()),
            gains=int((diff[:, i] > 0).sum()),
            losses=int((diff[:, i] < 0).sum()),
            interval=limits[:, i].tolist(),
        )
        for i, k in enumerate(contrasts)
    }


def grade(split, pin):
    ref = FIT if split == "dev" else SEALED
    dest = P / (split + "-result.json")
    if dest.exists() or not pin or sha(ref) != pin or not __debug__:
        raise ValueError("Check report and freeze digest")
    raw = D / (split + "-scores.jsonl.gz")
    inputs, ratings = verify_blind(split, ref, raw)
    source, archive, key = paths(split)
    if sha(key) != read(source)["references"]:
        raise ValueError("Reference closure changed")
    rows = scores(split, key, inputs, ratings)
    result = table(rows)
    result["types"] = len(Counter(r["letter"] for r in rows))
    result["groups"] = {
        code: {k: table([r for r in rows if r[code] == k]) for k in sorted({r[code] for r in rows})}
        for code in ("book", "pieces")
    }
    result["contrasts"] = p = pairs(rows)
    result["qualified"] = (
        split == "test" and len(rows) >= 128 and all(p[k]["interval"][0] > 0 for k in CONTROLS)
    )
    result["bindings"] = {
        str(k): sha(k)
        for k in [FIT, ref, raw, source, archive, key, Path(__file__).relative_to(Path.cwd())]
    }
    result["scope"] = split
    write(dest, result)
    print(sha(dest), result["qualified"], result["correct"], result["contrasts"])


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("split", choices=("dev", "test"))
    a.add_argument("pin")
    grade(**vars(a.parse_args()))
