"""Complete answer scoring. The key is opened only after joint authentication."""

import sys
import numpy as np
from . import study as s
from .study import c

SEED = 1200491


def compare(values):
    n = len(values)
    assert (
        values.shape == (n, 2, len(s.ARMS)) and n > 0 and np.isin(values, (0, 1)).all()
    )
    index = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
    output = {}
    for metric, totals, unit in [
        ("answer", values.sum(1), 2),
        ("pair", values.min(1), 1),
    ]:
        table = dict(
            n=n * unit,
            correct=dict(zip(s.ARMS, totals.sum(0).tolist(), strict=True)),
            paired={},
        )
        for other in ("original", "plane", "exchanged"):
            j = s.ARMS.index(other)
            delta = totals[:, s.ARMS.index("local")] - totals[:, j]
            cell = (values[:, :, 2] - values[:, :, j]).flatten() if unit == 2 else delta
            sampled = delta[index].sum(1) / (n * unit)
            table["paired"][other] = dict(
                difference=float(delta.sum() / (n * unit)),
                gains=int((cell > 0).sum()),
                losses=int((cell < 0).sum()),
                interval=np.quantile(sampled, [0.025, 0.975]).tolist(),
            )
        output[metric] = table
    output["improved"] = all(
        r["interval"][0] > 0 for r in output["answer"]["paired"].values()
    )
    return output


def main(pin):
    t = s.begin("result")
    sealed = s.read("sealed", pin)
    assert sealed["passed"]
    out = s.read("writing", sealed["writing"])
    data = s.read("data", sealed["data"])
    assert out["trace"] == sealed["trace"] and out["terminal"] == sealed["terminal"]
    bound = s.bind(
        s.R / "grade.py", s.path("sealed"), s.path("writing"), s.path("data")
    )
    rows = list(c.consume(s.PANEL, data["files"]["panel"]))
    records = list(c.consume(s.REPLIES, sealed["trace"]))
    # Recheck all preceding hashes before reading even the first key.
    for i, r in enumerate(records):
        for f, sha in r["files"].items():
            c.check(s.OUTPUT / str(i) / f, sha)
    keys = {r["id"]: r for r in c.consume(s.KEY, data["files"]["key"])}
    n = len(rows)
    assert len(keys) == n * 2
    valid = np.zeros((n, 2, len(s.ARMS)), dtype=np.int64)
    positions = np.full_like(valid, -1)
    within = np.zeros((n, 2), dtype=np.int64)
    info = []
    for seq, (r, ((index, name, arm), _, image)) in enumerate(
        zip(records, s.askall(rows), strict=True)
    ):
        assert (r["ordinal"], r["id"], r["arm"], r["png"]) == (index, name, arm, image)
        key = keys[name]
        i, j, k = index, (seq // len(s.ARMS)) % 2, s.ARMS.index(arm)
        within[i, j] = int(key["cell"])
        finish = r["complete"] and r["stopped"] in c.STOP
        hit = bool(finish and c.normalize(r["text"]) == c.normalize(key["answer"]))
        assert positions[i, j, k] == -1
        positions[i, j, k] = seq
        valid[i, j, k] = int(hit)
        info.append(
            dict(
                i=i,
                j=j,
                k=k,
                seq=seq,
                id=name,
                hit=hit,
                complete=finish,
                cell=key["cell"],
            )
        )
    assert positions.min() >= 0
    check = c.rows(s.MARKS, info)
    vector = [
        dict(found=src, scores=act)
        for src, act in zip(within.tolist(), valid.tolist(), strict=True)
    ]
    # No table identifiers or question wording in the public decision vectors.
    groups = {}
    for v in (0, 1):
        select = within == v
        groups["cell" if v else "other"] = dict(
            n=int(select.sum()),
            correct=dict(zip(s.ARMS, valid[select].sum(0).tolist(), strict=True)),
        )
    counts = {
        arm: dict(
            complete=sum(int(r["complete"]) for r in records if r["arm"] == arm),
            cap=sum(int(r["stopped"] == "cap") for r in records if r["arm"] == arm),
        )
        for arm in s.ARMS
    }
    s.publish(
        "result",
        t,
        bound,
        sealed=pin,
        marks=check,
        arms=s.ARMS,
        groups=groups,
        stops=counts,
        tables=n,
        draws=10000,
        seed=SEED,
        results=compare(valid),
        vectors=vector,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
