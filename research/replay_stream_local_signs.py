"""Check every local decision against all strong rectangles and both perfect matchings."""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from research import grade_stream_local_signs as study
from research import replay_stream_neighbors as audit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

run = study.trial
OUT = run.OUT / "replay.json"


def close(a, b):
    x, y, r, s = a
    u, v, q, t = b
    gap = max(u - r, x - q)
    return (
        -min(q - u, r - x) / 4 <= gap <= 12
        and abs((y + s) / 2 - (v + t) / 2) < 15
        and 0.5 <= (s - y) / (t - v) <= 2
    )


def predicted(pool, threshold):
    seeds = {i for i, m in enumerate(pool) if m[4] >= threshold}
    lower = threshold / (4 - 3 * threshold)
    weak = {i for i, m in enumerate(pool) if m[4] >= lower}
    some = seeds | {i for i in weak if any(close(pool[i][:4], pool[j][:4]) for j in seeds)}
    return {"ordinary": seeds, "global": weak, "local": some}


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and sha(study.OUT) == pin and not OUT.exists()
    data = read(study.OUT)
    f = run.verify(data["source"])
    choices = load_rows(run.RUN / "choices.jsonl.gz", f["files"]["choices.jsonl.gz"])
    grades = load_rows(study.SCORES, data["ledger"])
    groups = defaultdict(lambda: defaultdict(Counter))
    files = defaultdict(Counter)
    seen = set()
    checks = Counter()
    for (kind, t), (im, r, base, cut), c, g in zip(
        study.ref.sources(), run.material(), choices, grades, strict=True
    ):
        assert t["key"] == c["key"] == r["key"] == g["key"] and g["kind"] == kind
        im = im.convert("L")
        english = c["series"] == "english"
        marks = t["ink"]
        gold = set()
        first = set()
        for i, (x, y, r1, s) in enumerate(marks):
            if any(
                j != i and abs(y + s - v - b) < 30 and u <= r1 + 12 and x <= q + 12
                for j, (u, v, q, b) in enumerate(marks)
            ):
                gold.add(i)
                address = (kind, t["art"][i]["bitmap"])
                if address not in seen:
                    first.add(i)
                    seen.add(address)
        if kind == "fresh":
            files[t["group"]]["n"] += len(gold)
        proposals = base["proposed"]
        for name, ids in predicted(proposals, cut).items():
            keep = c["arms"][name]["indices"]
            a = g["arms"][name]
            assert ids == set(keep) and len(ids) == len(keep) == a["proposed"]
            boxes = [proposals[i][:4] for i in keep]
            if not english:
                boxes = [audit.tighten(im, m) for m in boxes]
            checks["ambiguous"] += audit.proof(im, marks, boxes, a, english)
            checks["matchings"] += 2
            checks["regions"] += len(ids)
            pure = set(a["clean"])
            clean_close = len(gold & pure)
            if kind == "fresh":
                files[t["group"]][name] += clean_close
            groups[kind][name].update(
                dict(
                    target=len(marks),
                    close=len(gold),
                    hit=len(a["hit"]),
                    clean=len(pure),
                    proposed=len(ids),
                    alarm=int(not marks and bool(ids)),
                    inorder=int(bool(marks) and a["inorder"]),
                    exact=int(bool(marks) and a["exact"]),
                    close_clean=clean_close,
                    unique_clean=len(first & pure),
                    unique=len(first),
                    pages=1,
                )
            )
        checks["pages"] += 1
    for k, group in groups.items():
        for m, n in group.items():
            assert all(data["groups"][k]["arms"][m][j] == v for j, v in n.items())
    matrix = np.asarray(
        [[files[k][m] for k in sorted(files)] for m in ["n", "ordinary", "global", "local"]]
    )
    assert matrix.shape == (4, 88)
    rng = np.random.Generator(np.random.PCG64(8123224))
    b = np.stack([np.bincount(rng.integers(88, size=88), minlength=88) for _ in range(10000)]) @ matrix.T
    d = b[b[:, 0] > 0].T
    intervals = {
        "local-ordinary": d[3] - d[1],
        "local-global": d[3] - d[2],
        "global-ordinary": d[2] - d[1],
    }
    extent = data["groups"]["fresh"]["interval"]
    assert d.shape[1] == extent["draws"]
    for name, a in intervals.items():
        assert np.allclose(
            np.quantile(a / d[0], [0.025, 0.975]), extent["contrasts"][name], atol=1e-15, rtol=0
        )
    stats = receipt(cg, start)
    assert stats["seconds"] < 2700
    write(
        OUT,
        dict(
            scores=pin,
            records=checks,
            counts=groups,
            draws=extent["draws"],
            bindings={p: sha(p) for p in [audit.HERE, "research/replay_stream_local_signs.py"]},
            cost=stats,
        ),
    )
    print(sha(OUT), checks, stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
