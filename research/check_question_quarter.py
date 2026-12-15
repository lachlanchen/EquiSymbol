"""Close the loop on the empirical variation and the sharp event bound."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import gzip
import json
import sys

import numpy as np


ROOT = Path("evidence/stream-v1/page-encoder/glance")
DATA = Path(".local/stream-v1/page-encoder/glance")
LIMIT = 0.25


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sealed(p, h):
    assert digest(p) == h
    return json.loads(p.read_bytes())


def main(result):
    read = sealed(ROOT / "contrast/result.json", result)
    latch = sealed(ROOT / "contrast/freeze.json", read["freeze"])
    ledger = DATA / "contrast/responses.jsonl.gz"
    assert digest(ledger) == latch["ledger"]
    table = []
    totals = Counter()
    for s in map(json.loads, gzip.open(ledger)):
        for k, v in s["diagnostics"].items():
            assert 0 <= v["tv"] <= LIMIT and 0.5 - 1e-12 <= v["normalizer"] <= 1 + 1e-12
            table.append((v["tv"], s["section"], s["index"], k))
            totals[k] += int(v["certified"])
    assert len(table) == read["verified"]["counts"]["charts"]
    for k in totals:
        assert totals[k] == sum(
            g["certificates"].get(k, {}).get("saved", 0)
            for panel in read["panels"].values()
            for g in panel.values()
        )
    target, section, i, net = max(table)
    archive = sealed(ROOT / "freeze.json", latch["original"])
    raw = DATA / "outputs/answers.jsonl.gz"
    assert digest(raw) == archive["files"][raw.name]
    offsets = {net: 0, net + "-erased": 0}
    laws = []
    for r in map(json.loads, gzip.open(raw)):
        n = r["sizes"][1]
        if (r["section"], r["index"]) != (section, i):
            for k in offsets:
                if k in r["scores"]:
                    offsets[k] += 4 * 96 * n
            continue
        for k, j in offsets.items():
            with (DATA / "outputs" / (k + ".logits")).open("rb") as f:
                f.seek(j)
                x = f.read(4 * 96 * n)
            assert sha256(x).hexdigest() == r["scores"][k]
            z = np.frombuffer(x, "<f4").astype("f8")
            a = np.exp(z - z.max())
            laws.append(a / a.sum())
        break
    p, q = laws
    v = p + q > 0
    m = np.divide(p * p, p + q, out=np.zeros_like(p), where=v)
    m /= m.sum()
    witness = m < p
    b = p[witness].sum()
    vq = q[witness].sum()
    out = m[witness].sum()
    assert abs(b - out - target) < 1e-12 and b * b <= out + 1e-12
    summary = dict(
        script=digest(Path(__file__)),
        result=result,
        proof=digest(ROOT.parents[1] / "theory/question_quarter.json"),
        checked=len(table),
        protected=totals,
        limit=LIMIT,
        largest=dict(
            panel=section,
            index=i,
            arm=net,
            variation=target,
            mass=b,
            control=vq,
            reweighted=out,
            lower_bound=b * b,
            addresses=int(witness.sum()),
        ),
    )
    print(summary)
    with (ROOT / "contrast/quarter.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks required")
    main(*sys.argv[1:])
