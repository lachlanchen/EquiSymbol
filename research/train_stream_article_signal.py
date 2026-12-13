"""One small conditional likelihood per editor from the actual number of pictured slots."""

from __future__ import annotations

import sys
import gzip
from time import perf_counter
from itertools import groupby
from hashlib import sha256

import numpy as np
import orjson
from scipy.special import softmax

from radial.stream_article_signal import Art, WIDTH, ARMS, RULE, ARTIFACT, QUESTIONS, CAPTIONS, Choice
from radial.stream_dispatch import Gate
from research import train_stream_dispatch as earlier
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

HERE = ARTIFACT.parent
DESIGN = HERE / "design.md"
VERIFIED = HERE.parent / "verification.json"
PRIOR = "fc4b9ca2ed1b695402157510f9faf376db30aca8bf7312095655c0df80f3aa0c"
DATA = earlier.train.data


def bindings():
    if not __debug__ or sha(DESIGN) != RULE or sha(VERIFIED) != PRIOR:
        raise ValueError("Require a registered design and authenticated prior outcome")
    earlier.verified(QUESTIONS)
    return {
        str(f): sha(f)
        for f in (
            DESIGN,
            VERIFIED,
            earlier.ARTIFACT,
            DATA.FILE,
            earlier.FILE,
            "radial/stream_article_signal.py",
            "radial/stream_shared_editor.py",
            "radial/stream_dispatch.py",
            "radial/stream_edition.py",
            "research/train_stream_article_signal.py",
            "research/train_stream_dispatch.py",
        )
    }


def sizes(labels, keep):
    """Read displayed positions and check against the physical-address index."""
    train = read(DATA.FILE)
    for f in ("index.npy", "links.jsonl.gz"):
        assert sha(DATA.FOLDER / f) == train["assets"][f]
    table = np.load(DATA.FOLDER / "index.npy", allow_pickle=False)
    assert len(table) == 2 * len(labels)
    values = table["unique"]
    count = values[1::2].astype(int)
    assert np.all(values[::2] == 0) and count.min() >= 0 and count.max() < WIDTH
    recon = np.zeros((WIDTH, len(ARMS)), np.int64)
    pos = 0
    with gzip.open(DATA.FOLDER / "links.jsonl.gz", "rb") as f:
        groups = groupby((orjson.loads(line) for line in f), key=lambda r: r[0])
        index, group = next(groups)
        for i, (_, page) in enumerate(earlier.docs.scan(earlier.docs.SHELF / "fit.db")):
            if i < index:
                continue
            assert i == index
            eligible = int(sha256(str(page.group).encode()).hexdigest()[:16], 16) % 10 != 0
            sig = earlier.h(page.text())
            for j, s, _, task, question, _, stages, *_ in group:
                assert (
                    j == i and sig == s and labels[pos] == earlier.CODES[task] and eligible == keep[pos]
                )
                assert len(stages) == count[pos] and all(v in CAPTIONS for v in stages)
                if eligible:
                    recon[len(stages), earlier.CODES[task]] += 1
                pos += 1
            index, group = next(groups, (None, None))
            if index is None:
                break
    assert pos == len(labels)
    return count, recon


def scores(p, labels):
    rank = p.argmax(1)
    return dict(
        n=len(rank),
        correct=int((rank == labels).sum()),
        confusion=np.bincount(3 * labels + rank, minlength=9).reshape(3, 3).tolist(),
        log_loss=float(-np.log(p[np.arange(len(rank)), labels]).mean()),
    )


def verified(pin):
    if sha(ARTIFACT) != pin:
        raise ValueError("Supply an external fit pin")
    obj = read(ARTIFACT)
    assert obj["bindings"] == bindings() and obj["swap_check"] and obj["parameters"] == 21
    return Art.load(pin)


def main(pin):
    start = perf_counter()
    limits = cpu()
    fixed = bindings()
    assert pin == RULE and not ARTIFACT.exists()
    prior = earlier.verified(QUESTIONS)
    x, labels, keep, info = earlier.material()
    assert all(prior[k] == v for k, v in info.items())
    feature, recon = sizes(labels, keep)
    counts = np.bincount(3 * feature[keep] + labels[keep], minlength=WIDTH * 3).reshape(WIDTH, 3)
    assert np.array_equal(recon, counts) and int(recon.sum()) == 177919
    art = Art(counts)
    first = softmax(x @ Gate.load(QUESTIONS).weights.astype("f8"), axis=1)
    after = first * art.likelihood[feature]
    after /= after.sum(1, keepdims=True)
    test = {}
    for label, mask in (("train", keep), ("withheld", ~keep)):
        baseline = scores(first[mask], labels[mask])
        assert prior["tests"][label]["correct"] == baseline["correct"]
        test[label] = dict(
            initial=baseline,
            revised=scores(after[mask], labels[mask]),
            changes=int((first[mask].argmax(1) != after[mask].argmax(1)).sum()),
        )
    error = 0.0
    for i in np.where(~keep)[0]:
        a = Choice(ARMS[int(first[i].argmax())], tuple(first[i]), "")
        b = art.update(a, int(feature[i]))
        assert b.arm == ARMS[int(after[i].argmax())]
        error = max(error, float(np.abs(b.probabilities - after[i]).max()))
    assert error < 1e-12 and fixed == bindings()
    cost = receipt(limits, start)
    assert not cost["swap_bytes"]
    write(
        ARTIFACT,
        dict(
            bindings=fixed,
            rule=RULE,
            questions=QUESTIONS,
            routes=list(ARMS),
            stages=list(CAPTIONS),
            counts=counts.tolist(),
            parameters=counts.size,
            families=info["learning_families"],
            tests=test,
            error=error,
            swap_check=True,
            cost=cost,
        ),
    )
    verified(sha(ARTIFACT))
    print("checked", sha(ARTIFACT), counts.tolist(), test["withheld"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
