"""Real TRAIN masks with a fully specified artificial uncertainty law."""

import sys
from pathlib import Path
import numpy as np
from research.document_eye import raw, study as z
from research.document_eye.study import c, s
from . import law

A = c.BASE / "visual-overlap"
CODE = Path("research/visual_overlap")

RULES = {
    "protocol.md": "89620a79791947410492524134661b6d13c138d8ab4da5f83a48d887f2cc377f",
    "population.md": "1a0ff17f872d7eba1fe965aa733e0e385f56817034044f0b705313f511f0d0e3",
    "grid.json": "a824d7ab63a9eeac770247110cc23cdcb0fb41e726cab97986887140749c396a",
    "kernel.json": "389b8de0de3327274484650acd866cb5bedfbd7a66b42af05cd95c299fd3d240",
}


def mask(row):
    values = []
    for label, bpe in zip(row["labels"], row["document"], strict=True):
        values.extend([label != "O"] * sum(not ch.isspace() for ch in bpe.lstrip("▁")))
    return np.array(values, dtype=bool)


def summary(rows):
    def both(v):
        return dict(median=float(np.median(v)), max=float(max(v)), total=float(sum(v)))

    scores = {}
    for arm in ("exact", "full", "grid", "plugin"):
        records = [r[arm] for r in rows]
        scores[arm] = dict(
            changes=sum(m["changed"] for m in records),
            loss=both([m["regret"] for m in records]),
            worse=sum(m["regret"] > law.EPS for m in records),
            mean=float(np.mean([m["actual"] for m in records])),
        )
        if "size_ties" in records[0]:
            scores[arm].update(
                length_tie=sum(m["size_ties"] > 1 for m in records),
                boundary_tie=sum(m["extra_at_cutoff"] > 0 for m in records),
            )
    stats = {
        k: {j: both([r[k][j] for r in rows]) for j in rows[0][k]}
        for k in ("seconds", "storage")
    }
    return dict(scores=scores, locations=both([r["n"] for r in rows]), **stats)


def main(pin):
    key = "result"
    assert not (A / "result.json").exists()
    c.verify({str(A / k): v for k, v in RULES.items()})
    theorem = []
    for name in ("kernel", "grid"):
        item = c.read(A / (name + ".json"))
        for path, data in item["modules"].items():
            theorem.append(c.check(path, data["source"]))
    t, bound = s.begin(
        "visual-overlap",
        *(A / k for k in RULES),
        *theorem,
        CODE / "__init__.py",
        CODE / "bench.py",
        CODE / "law.py",
        z.S / "__init__.py",
        z.S / "overlap.py",
        z.R / "study.py",
        z.R / "raw.py",
        z.R / "fetch.py",
        z.path("reservation"),
    )
    source = z.read("reservation", pin)
    eligible = {r["i"]: r for r in z.lines(source, "train.gz") if r["allowed"]}
    file = z.source(source["archive"])
    bound_test = law.bounds()
    small = law.check_small()
    print(small, "limit", bound_test["max_relative"], flush=True)
    rows = []
    for i, sha, r in raw.rows(file, "train"):
        if i not in eligible:
            continue
        assert sha == eligible[i]["row"]
        a = mask(r)
        if not 512 <= len(a) <= 8192 or not a.any():
            continue
        y = law.mixture(a)
        m = law.population(y, law.PROB)
        rows.append(
            dict(
                i=i,
                source=sha,
                mask=c.digest(a.tobytes()),
                mixture=c.digest(y.tobytes() + law.PROB.astype("<f8").tobytes()),
                **m,
            )
        )
        if len(rows) % 4 == 0:
            print(len(rows), m["n"], "addresses", flush=True)
        if len(rows) == 64:
            break
    assert len(rows) == 64
    data = c.rows(A / "rows.jsonl.gz", rows)
    c.verify(bound)
    print(
        key,
        c.save(
            A / "result.json",
            dict(
                stage=key,
                bindings=bound,
                cost=c.cost(t),
                reservation=pin,
                rows=data,
                documents=len(rows),
                sweep=bound_test,
                exhaustive=small,
                **summary(rows),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
