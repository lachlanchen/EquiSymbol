"""Reconstruct the two camera timings and compare to the earlier independent photo calls."""

from statistics import median
import sys
from collections import Counter

from research.visual_dialogue import common as c


def audit(seal):
    base = c.BASE / "reading-speed"
    root = c.HOME / "reading-speed" / "record"
    p = base / "result.json"
    ref = c.read(p, seal)
    c.verify(ref["bindings"])
    summary = ref["summary"]
    views = list(c.consume(root / "views.jsonl.gz", ref["files"]["views"]))
    c.check(root / "outputs.zip", ref["files"]["replies"])
    rows = list(c.consume(root / "observations.jsonl.gz", ref["files"]["timing"]))
    prev = c.read(c.BASE / "print-transfer" / "answers.json", ref["source"])
    earlier = list(
        c.consume(
            c.HOME / "print-transfer/replies/answers.jsonl.gz",
            prev["files"]["answers.jsonl.gz"],
        )
    )
    assert len(views) == 852 and len(rows) == 144 and len(earlier) == 768
    assert all(
        u["source"] == v["frame"] and u["group"] == v["group"]
        for u, v in zip(views[:768], earlier, strict=True)
    )
    for k, s in summary.items():
        data = [row for row in views if row["group"] == k or k == "all"]
        assert len(data) == s["n"]
        same = Counter()
        for r in data:
            a, b = (r["version"][m] for m in ("cpu", "cuda"))
            for key in ("positions", "words", "crops", "geometry", "proposed"):
                assert r["same"][key] == (a[key] == b[key])
            assert r["same"]["cuts"] == all(
                a[k] == b[k] for k in ("positions", "words", "crops")
            )
            same.update(r["same"])
        assert same == s["same"]
        for m in ("cpu", "cuda"):
            assert s["seconds"][m] == sum(d["version"][m]["seconds"] for d in data)
            assert s["positions"][m] == sum(d["version"][m]["n"] for d in data)
    requests = [
        q
        for group in ("en", "zh", "science")
        for q in [u for u in earlier if u["group"] == group][:8]
    ]
    exact = Counter()
    for rank, r in enumerate(rows):
        i = (rank // 2) % 24
        j = rank // 48
        assert (r["pass_id"], r["i"]) == (j, i)
        assert r["device"] == ("cpu", "cuda")[(rank + i + j) % 2]
        first = requests[i]
        assert first["frame"] == r["source"]
        old = first["turns"]["photo"]
        if all(old[k] == r[k] for k in ("marks", "packet", "limit", "record")):
            exact[r["device"]] += 1
    for m, t in ref["timing"].items():
        block = [u for u in rows if u["device"] == m]
        parts = [
            sum(u["seconds"] for u in block if u["pass_id"] == j) for j in range(3)
        ]
        assert parts == t["seconds"] and t["median_s"] == median(parts)
        assert sum(u["reproduced"] for u in block) == t["reproduced"]
    print(
        c.save(
            base / "audit.json",
            dict(
                source=seal,
                reference=ref["source"],
                views=len(views),
                trials=len(rows),
                matching_independent_calls=exact,
                code=c.sha("research/reading_speed/audit.py"),
            ),
        )
    )


if __name__ == "__main__":
    audit(*sys.argv[1:])
