"""A second, float64 all-address comparison without the inference search operator."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import sys
import time
import numpy as np
import torch
from safetensors.torch import load_file
from research.train_stream_typebank import PINS, FIT, STATE, MEANS
from research.check_stream_typebank import OUT, ANSWERS
from research.stream_print_bank import BANK, OPT, QUERY, LABELS, PUBLIC, check, NOVEL
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_typebank import Encoder

RESULT = PUBLIC / "letter-recount.json"


def matching(gallery, q, known):
    drifts = []
    gaps = []
    for i in range(0, len(q), 64):
        z = q[i : i + 64].astype("float64") @ gallery.T
        a = z.argmax(1)
        j = np.arange(len(z))
        if not np.array_equal(a, known["address"][i : i + len(z)]):
            raise AssertionError("mode drift")
        peak = z[j, a]
        z[j, a] = -np.inf
        drifts.append(abs(peak - known["score"][i : i + len(z)]))
        gaps.append(peak - z.max(1))
    return dict(
        max_error=float(np.max(np.concatenate(drifts))), min_gap=float(np.min(np.concatenate(gaps)))
    )


def norm(x):
    d = np.linalg.norm(x, axis=1, keepdims=True)
    assert (d > 0).all()
    return x / d


@torch.inference_mode()
def run(pin):
    start = time.perf_counter()
    cg = cpu()
    if sha(OUT) != pin or RESULT.exists():
        raise ValueError("wrong release")
    r = read(OUT)
    assert sha(FIT) == r["fit"] and sha(STATE) == read(FIT)["state"] and sha(MEANS) == read(FIT)["means"]
    check(PINS, BANK, OPT, QUERY, LABELS)
    with np.load(QUERY, allow_pickle=False) as d:
        query, y, f = d["images"], d["addresses"], d["faces"]
    ledger = list(load_rows(ANSWERS, r["ledger"]))
    qhash = [sha256(q.tobytes()).hexdigest() for q in query]
    assert qhash == [s["query"] for s in ledger] and len(set(qhash)) == len(qhash)
    pred = {
        k: dict(
            address=np.array([t["arms"][k]["values"] for t in ledger]),
            score=np.array([t["arms"][k]["score"] for t in ledger]),
        )
        for k in r["arms"]
    }
    unique = np.unique(y)
    assert unique.tolist() == list(range(NOVEL))
    with np.load(BANK, allow_pickle=False) as d:
        support, classes = d["images"], d["addresses"]
    n = int(classes.max() + 1)
    owners = defaultdict(set)
    raw = np.zeros((n, 48 * 48), dtype="float64")
    for i in range(0, len(support), 256):
        images = support[i : i + 256]
        labels = classes[i : i + 256]
        vectors = norm(images.reshape(len(images), -1).astype("float64"))
        for im, key, h in zip(images, labels, vectors, strict=True):
            raw[key] += h
            owners[sha256(im.tobytes()).digest()].add(int(key))
    assert not {bytes.fromhex(t) for t in qhash}.intersection(owners)
    del support
    with np.load(OPT, allow_pickle=False) as d:
        trained = d["images"]
        groups = d["categories"]
    addressed = np.array(
        [next(iter(owners[sha256(im.tobytes()).digest()])) for im in trained], dtype=int
    )
    assert all(len(owners[sha256(im.tobytes()).digest()]) == 1 for im in trained)
    assert (
        np.array_equal(addressed, groups.astype(int) + NOVEL) and not np.intersect1d(addressed, y).size
    )
    del trained
    raw_check = matching(norm(raw), norm(query.reshape(len(query), -1).astype("float64")), pred["raw"])
    del raw
    net = Encoder()
    net.load_state_dict(load_file(STATE))
    net.eval()
    z = torch.cat([net(b.float() / 255.0) for b in torch.from_numpy(query)[:, None].split(73)]).numpy()
    gal = load_file(MEANS)["vectors"].double().numpy()
    learned = matching(gal, z, pred["learned"])
    assert np.array_equal(pred["moved"]["address"], (pred["learned"]["address"] + 1) % n)
    hit = {a: pred[a]["address"] == y for a in pred}
    for a, v in hit.items():
        assert int(v.sum()) == r["metrics"][a]["correct"]
        for k in set(f):
            assert int(v[f == k].sum()) == r["metrics"][a]["faces"][str(k)]["correct"]

    def code(k):
        return [ord(labels[i]) for i in k]

    labels = LABELS.read_text()
    error = []
    for j in np.nonzero(~hit["learned"])[0]:
        error.append(
            dict(i=int(j), values=code((y[j], pred["learned"]["address"][j], pred["raw"]["address"][j])))
        )
    write(
        RESULT,
        dict(
            primary=pin,
            fit=r["fit"],
            prior=PINS,
            program=sha(__file__),
            rows=len(y),
            identities=len(unique),
            masks=len(owners),
            disjoint=True,
            train=len(groups),
            learned=learned,
            raw=raw_check,
            errors=error,
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), raw_check, learned, error, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
