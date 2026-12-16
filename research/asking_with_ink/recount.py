"""Recount the paired book experiments without running the reader or writer."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def check(p, pin):
    if sha256(p.read_bytes()).hexdigest() != pin:
        raise ValueError(p)
    return p


def verify(public, signed):
    private = Path(".local/stream-v1") / public.name

    def doc(f, pin):
        return json.loads(check(public / (f + ".json"), pin).read_bytes())

    def read(f, pin):
        with gzip.open(check(private / (f + ".jsonl.gz"), pin), "rb") as z:
            yield from map(json.loads, z)

    result = doc("result", signed)
    titles = doc("titles", result["titles"])
    images = doc("illustrations", result["freeze"])
    words = doc("reading", result["reading"])
    boundary = doc("intervals", titles["answers"])
    assert words["freeze"] == result["freeze"] and boundary["fit"] == titles["fit"]
    check(public / "fit.json", titles["fit"])
    data = Path(".local/stream-v1/illustrated/referents/books/dev.npz")
    with np.load(check(data, boundary["source"]), allow_pickle=False) as d, np.load(
        check(private / "answers.npz", boundary["files"]["answers.npz"]), allow_pickle=False
    ) as a:
        rows, v = d["row"], d["valid"]
        idx = rows[:, 3]
        first = v[idx]
        targets = 257 * v[:, 0] + v[:, 1] + 1
        y = {
            k: np.logical_or.reduceat((np.repeat(257 * c[:, 0] + c[:, 1], rows[:, 4]) == targets), idx)
            for k, c in a.items()
        }
        assert len(rows) == 102634
        single = first[:, 0] == first[:, 1]
        one = rows[:, 1] == rows[:, 2]
        for name, mask in dict(
            all=np.ones(len(rows), bool), single=single, long=~single, one_field=one, two_fields=~one
        ).items():
            m = titles["exact"][name]
            assert int(mask.sum()) == m["n"]
            for k, hits in y.items():
                assert m[k] == int(hits[mask].sum())
            b, c = (y[k][mask] for k in boundary["modes"][:2])
            assert [m[k] for k in ("both", "gains", "losses")] == [
                int((b & c).sum()),
                int((b & ~c).sum()),
                int((~b & c).sum()),
            ]
    observations = []
    inputs = read("visits", images["visits"])
    outputs = read("issued", images["returns"])
    seen = read("reading", words["signals"])
    decisions = read("outcomes", result["ledger"])
    for i, (q, p, g, z) in enumerate(zip(inputs, outputs, seen, decisions, strict=True)):
        assert int(q["uid"]) == int(p["uid"]) == int(g["uid"]) == z["uid"] == i
        assert z["family"] == i // 4 and z["reverse"] == i % 2
        assert p["question"] == g["question"] == q["question"]
        assert p["article"] == g["article"] == q["visit"].get("source")
        assert p["status"] == q["visit"]["status"] == z["entry_status"]
        assert (p["reply"] is None) == (p["status"] != "found")
        assert z["answer"] == g["answer"]["hash"]
        if p["reply"] is not None:
            assert p["reply"]["stop"] == g["answer"]["stop"]
        bits = z["grades"]
        for row in bits.values():
            assert row["main"] == all(
                row[k] for k in ("entry", "valid", "name", "tone", "pictures", "ended")
            )
        observations.append(z)
    assert len(observations) == 1024
    draws = np.random.default_rng(result["seed"]).integers(0, 256, (result["draws"], 256))
    changes = 0
    for lang, totals in result["results"].items():
        take = [q["grades"] for q in observations if lang == "all" or q["language"] == lang]
        assert len(take) == totals["n"]
        for k, report in totals["outcomes"].items():
            b = np.array([a[k]["main"] for a in take], int).reshape(256, -1)
            assert report["families_all"] == int(b.min(1).sum()) and report["families_any"] == int(
                b.max(1).sum()
            )
            for tag in take[0][k]:
                assert report[tag] == sum(int(d[k][tag]) for d in take)
        for k, change in totals["query_minus"].items():
            d = np.array([int(a["query"]["main"]) - int(a[k]["main"]) for a in take]).reshape(256, -1)
            assert int((d > 0).sum()) == change["gain"] and int((d < 0).sum()) == change["loss"]
            assert d.mean() == change["delta"]
            assert np.array_equal(
                np.percentile(d.sum(1)[draws].sum(1) / d.size, [2.5, 97.5]), change["ci"]
            )
            changes += 1
    return dict(
        titles=len(rows), answers=len(observations), verified_intervals=changes, seed=result["seed"]
    )


if __name__ == "__main__":
    print(verify(Path(sys.argv[1]), sys.argv[2]))
