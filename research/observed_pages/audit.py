"""Independent audit of the local application's fixed outputs and matched intervals."""

from __future__ import annotations
import sys
from pathlib import Path
from unicodedata import normalize
import numpy as np
import pyarrow.parquet as pq
from . import study as s, client
from .study import c, source


def clean(x):
    return "".join(
        ch for ch in normalize("NFKC", x or "").casefold() if not ch.isspace()
    )


def similarity(a, b):
    """Unit-cost edit distance normalized by the longer spelling."""
    if len(a) < len(b):
        a, b = b, a
    if not a:
        return 1.0
    col = list(range(len(b) + 1))
    for i, x in enumerate(a):
        new = [i + 1]
        for j, y in enumerate(b):
            new.append(min(1 + new[-1], 1 + col[j + 1], col[j] + (x != y)))
        col = new
    return (len(a) - col[-1]) / len(a)


def official(cases):
    answer = {}
    for part, (path, n, pin) in enumerate(source.members()):
        source.check(path, n, pin)
        asked = {x["offset"]: x for x in cases if x["part"] == part}
        start = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512,
            columns=["id", "question", "answers", "dataset_name"],
            use_threads=False,
        ):
            for i in range(start, start + len(batch)):
                if i in asked:
                    obs = asked.pop(i)
                    row = batch.slice(i - start, 1).to_pylist()[0]
                    assert (
                        row["id"] == obs["id"] and row["dataset_name"] == obs["dataset"]
                    )
                    assert (
                        c.digest(row["question"]) == obs["question"]
                        and obs["id"] not in answer
                    )
                    answer[obs["id"]] = {clean(y) for y in row["answers"] or []} - {""}
            start += len(batch)
        assert not asked
    assert len(answer) == len(cases)
    return answer


def weights(lengths, draws=10000):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    all_counts = []
    for n in lengths:
        start = rng.integers(n, size=(draws, (n + 1) // 2))
        index = np.arange(draws)
        counts = np.zeros((draws, n), np.float64)
        for j in range(n):
            counts[index, (start[:, j // 2] + (j % 2)) % n] += 1
        assert (counts.sum(1) == n).all()
        all_counts.append(counts)
    return np.column_stack(all_counts) / sum(lengths)


def endpoints(counts, x):
    block = counts @ x
    ordered = np.sort(block, axis=0)

    def percentile(t):
        z = t * (len(block) - 1)
        a = int(z)
        return ordered[a] + (z - a) * (ordered[a + 1] - ordered[a])

    return np.stack([x.mean(0), percentile(0.025), percentile(0.975)], axis=-1)


def main(pin):
    begin, manifest = s.begin(
        "audit",
        s.path("client"),
        s.path("result"),
        s.R / "result.py",
        s.R / "client.py",
        Path("ilm_client.py"),
        s.A / "observations.jsonl.gz",
    )
    release = s.read("result", pin)
    report = s.read("client", release["client"])
    assert report["reservation"] == client.RESERVE and release["seed"] == s.SEED
    cases, questions = s.inputs(s.read("reserve", client.RESERVE))
    assert len(cases) == len(questions) == 160
    items = list(c.consume(s.W / client.SAVE, report["files"][client.SAVE]))
    grades = list(c.consume(s.A / "observations.jsonl.gz", release["observations"]))
    assert len(items) == len(grades) == report["completed"] == 1920
    consumed = set()
    layout = {}
    for x, ask, obs in zip(items, s.plan(cases), grades, strict=True):
        assert all(x[k] == v for k, v in ask.items()) and x["elapsed"] > 0
        a = (x["id"], x["mode"], x["side"])
        assert a not in consumed
        consumed.add(a)
        assert obs["serial"] == x["serial"] and obs["index"] == x["index"]
        assert (
            obs["side"] == x["side"]
            and obs["arm"] == x["mode"]
            and obs["seconds"] == x["elapsed"]
        )
        assert (obs["status"], obs["marks"], obs["complete"]) == (
            x["stop"],
            x["marks"],
            x["complete"],
        )
        files = x["files"]
        if files:
            key = (files["png"], files["ink"])
            if key not in layout:
                picture, tape = [c.check(client.FILE / h, h).read_bytes() for h in key]
                assert client.confirm(picture, tape, x["positions"]) == x["marks"]
                layout[key] = x["positions"]
            assert x["positions"] == layout[key] and x["marks"] == len(layout[key])
        else:
            assert not x["marks"] and not x["complete"]
    gold = official(cases)
    cells = {}
    diffs = []
    for x, r in zip(items, grades, strict=True):
        norms = gold[x["id"]]
        y = clean(x["answer"])
        kept = bool(y and x["complete"] and x["marks"] > 0)
        assert bool(y) == r["spelling"]
        truth = int(kept and y in norms)
        sim = max((similarity(y, z) for z in norms), default=0.0) if kept else 0.0
        assert truth == r["exact"]
        diffs.append(abs(sim - r["similarity"]))
        cells[x["id"], x["mode"], x["side"]] = [truth, sim, x["elapsed"], x["complete"]]
    n = 0
    groups = {v: [r["id"] for r in cases if r["dataset"] == v] for v, _, _ in s.KINDS}
    assert list(map(len, groups.values())) == [64, 32, 32, 32]
    for key, group in release["summary"].items():
        scale = list(groups.values()) if key == "pooled" else [groups[key]]
        ids = [i for part in scale for i in part]
        w = weights([len(part) for part in scale])
        assert group["n"] == len(ids)
        assert group["empty"] == sum(not gold[x] for x in ids)
        arrays = {}
        for arm in s.METHODS:
            rows = group["decisions"][arm]
            for side in s.PICTURES:
                outputs = np.array([cells[i, arm, side] for i in ids])
                arrays[arm, side] = outputs[:, :2]
                v = rows[side]
                assert (v["n"], v["exact"], v["complete"]) == (
                    len(ids),
                    outputs[:, 0].sum(),
                    outputs[:, 3].sum(),
                )
                diffs.append(abs(v["similarity"] - outputs[:, 1].mean()))
                assert abs(v["total_seconds"] - outputs[:, 2].sum()) <= 1e-8
        for arm in s.METHODS:
            for cmp, other in [
                ("source", (arm, "displaced")),
                ("wide", ("wide", "original")),
            ]:
                expected = group["decisions"][arm][cmp]
                fixed = np.array(
                    [[row[t] for t in ("mean", "low", "high")] for row in expected]
                )
                independently = endpoints(w, arrays[arm, "original"] - arrays[other])
                diffs.append(abs(independently - fixed).max().item())
                n += len(expected)
    assert max(diffs) < 2e-12 and n == 120
    s.finish(
        "audit",
        begin,
        manifest,
        result=pin,
        verified=True,
        queries=len(cases),
        responses=len(items),
        unique_pixel_pairs=len(layout),
        draws=10000,
        seed=s.SEED,
        intervals=n,
        max_error=max(diffs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
