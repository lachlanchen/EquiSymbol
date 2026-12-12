"""An address among 21,760 visual choices. Predict before opening query identities."""

from __future__ import annotations
import sys
import time
import numpy as np
from safetensors.torch import load_file
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write
from research.stream_print_bank import check, SEED, BANK, QUERY, PRIVATE, PUBLIC, digest
from research.train_stream_typebank import restore, PINS, MEANS
from radial.stream_typebank import Table, embed, compile_bank

ANSWERS = PRIVATE / "letter-output.jsonl.gz"
OUT = PUBLIC / "letters.json"


def record(model, images):
    trial = {}
    for kind, keyspace, encoder in model:
        start = time.perf_counter()
        vectors = embed(encoder, images)
        result = keyspace.predict(vectors)
        if keyspace.recover(result) != result.addresses:
            raise ValueError("carrier mismatch")
        trial[kind] = dict(
            values=result.addresses,
            score=result.scores,
            margin=result.leads,
            carrier=digest(result.packet),
            bytes=len(result.packet),
            bank=result.bank,
            seconds=time.perf_counter() - start,
        )
    return trial


def compare(trial, y, f, size):
    n = len(y)
    new = np.unique(y)
    assert len(f) == n
    hits = {}
    metrics = {}
    for a, t in trial.items():
        indices = np.array(t["values"])
        if len(indices) != n or indices.min() < 0 or indices.max() >= size:
            raise ValueError("invalid predictions")
        hit = indices == y
        hits[a] = hit
        metrics[a] = dict(
            correct=int(hit.sum()),
            macro_by_query=float(hit.mean()),
            faces={
                str(i): dict(correct=int(hit[f == i].sum()), n=int((f == i).sum())) for i in np.unique(f)
            },
            ties=int((np.array(t["margin"]) == 0).sum()),
        )
    ids, inverse, frequency = np.unique(y, return_inverse=True, return_counts=True)

    def family(k):
        return np.bincount(inverse, weights=hits[k]) / frequency

    for a, row in metrics.items():
        row["mean_by_identity"] = float(family(a).mean())
    delta = family("learned") - family("raw")
    rng = np.random.Generator(np.random.PCG64(SEED))
    dist = np.concatenate(
        [delta[rng.integers(len(ids), size=(250, len(ids)))].mean(axis=1) for _ in range(40)]
    )
    interval = np.quantile(dist, [0.025, 0.975]).tolist()
    best = np.asarray(trial["learned"]["values"])
    moved = np.asarray(trial["moved"]["values"])
    readdressed = moved == (best + 1) % size
    unique = np.asarray(trial["learned"]["margin"]) > 0
    controls = dict(
        followed=int(readdressed.sum()),
        unique=int(unique.sum()),
        unexplained=int((~readdressed & unique).sum()),
    )
    ok = bool(
        len(new) >= 300
        and metrics["learned"]["mean_by_identity"] > 0.5
        and interval[0] > 0
        and controls["unexplained"] == 0
    )
    return dict(
        metrics=metrics,
        move=controls,
        n=n,
        identities=len(new),
        gain=float(delta.mean()),
        ci=interval,
        improved=int((delta > 0).sum()),
        declined=int((delta < 0).sum()),
        correct_both=int((hits["raw"] & hits["learned"]).sum()),
        wrong_both=int((~hits["raw"] & ~hits["learned"]).sum()),
        pass_transfer=ok,
    )


def run(pin):
    cg = cpu()
    start = time.perf_counter()
    if OUT.exists() or ANSWERS.exists():
        raise FileExistsError("original predictions retained")
    data = check(PINS, QUERY, BANK)
    net, table = restore(pin)
    n = data["identities"]
    with np.load(BANK, allow_pickle=False) as db:
        ink = db["images"]
        idx = db["addresses"]
    ref = {digest(x) for x in ink}
    # Rebuild the raw picture index on CPU using the same admitted views.
    raw = Table(compile_bank(None, ink, idx, n))
    del ink, idx
    shuffled = Table(load_file(MEANS)["vectors"].roll(1, dims=0))
    with np.load(QUERY, allow_pickle=False) as q:
        pages = q["images"]
    hashes = list(map(digest, pages))
    if len(set(hashes)) != len(pages) or ref.intersection(hashes):
        raise ValueError("duplicated query")
    trial = record([("raw", raw, None), ("learned", table, net), ("moved", shuffled, net)], pages)
    fields = ("values", "score", "margin")
    output = save_rows(
        ANSWERS,
        (
            dict(query=h, arms={a: {k: t[k][i] for k in fields} for a, t in trial.items()})
            for i, h in enumerate(hashes)
        ),
    )
    # The response file above is sufficient to reconstruct every score.
    rows = list(load_rows(ANSWERS, output))
    assert [r["query"] for r in rows] == hashes
    reconstructed = {a: {k: [r["arms"][a][k] for r in rows] for k in fields} for a in trial}
    with np.load(QUERY, allow_pickle=False) as q:
        y = q["addresses"]
        f = q["faces"]
    assert max(y) < data["held"] and len(np.unique(y)) == data["queried_identities"]
    results = compare(reconstructed, y, f, n)
    del raw
    assert check(PINS, BANK, QUERY) == data
    report = dict(
        fit=pin,
        sources=PINS,
        implementation=sha(__file__),
        ledger=output,
        cost=receipt(cg, start),
        arms={a: {k: v for k, v in t.items() if k not in fields} for a, t in trial.items()},
        **results,
    )
    write(OUT, report)
    print(sha(OUT), results, report["cost"])


if __name__ == "__main__":
    run(sys.argv[1])
