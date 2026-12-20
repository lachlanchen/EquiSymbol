"""Read back the photographed questions and the two sets of generated glyphs."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np

from .read import (
    c,
    start,
    learn,
    s,
    frames,
    inventory,
    E,
    OUT,
    EMIT,
    ORDER,
    order,
    output,
    N,
)

FINAL = E / "result.json"


def verify(seal):
    pack = c.read(EMIT, seal)
    c.verify(pack["bindings"])
    front, sample, photos = inventory(pack["source"])
    assert (front["camera"], front["panel"]) == (pack["camera"], pack["panels"])
    files = {name: c.check(OUT / name, h) for name, h in pack["files"].items()}
    responses = list(
        c.consume(files["answers.jsonl.gz"], pack["files"]["answers.jsonl.gz"])
    )
    assert pack["calls"] == 2 * len(responses)
    seen = set()
    with ZipFile(files["glyphs.zip"]) as z, ZipFile(photos) as pictures:
        for k, (row, (item, opt)) in enumerate(zip(responses, sample, strict=True)):
            frames.recover(pictures, item)
            assert all(row[f] == item[f] for f in ("id", "view", "group", "frame"))
            assert tuple(row["order"]) == order(k)
            for m in ORDER:
                call = row["turns"][m]
                assert call["limit"] == item["limit"]
                assert call["plan"]["selected"] == (
                    opt["selected"] if m == "choice" else "photo"
                )
                assert call["marks"] == call["files"]["decisions.eqg"]
                assert call["packet"] == call["files"]["answer.eqg"]
                output.replay(z, call, seen)
        assert {f + ".eqg" for f in seen} == set(z.namelist())
    return pack, responses


def combine(group, data, refs):
    assert len(data) == 2 * N and all(r["group"] == group for r in data)
    assert all(data[i]["id"] == data[i + 1]["id"] for i in range(0, len(data), 2))
    assert tuple(r["view"] for r in data) == frames.VIEWS * N
    report = {}
    joint = {}
    for m in ORDER:
        calls = [r["turns"][m] for r in data]
        results = [
            learn.assess(group, v, refs[r["id"]])
            for r, v in zip(data, calls, strict=True)
        ]
        hit = np.array([v["hit"] for v in results], dtype=bool).reshape((-1, 2))
        joint[m] = hit.all(1)
        report[m] = dict(
            images=len(calls),
            attempts=len(hit),
            seconds=sum(a["seconds"] for a in calls),
            median_s=float(np.median([a["seconds"] for a in calls])),
            route=Counter(x["plan"]["used"] for x in calls),
            selected=Counter(x["plan"]["selected"] for x in calls),
            fallback=Counter(x["plan"]["fallback"] or "none" for x in calls),
            stops=Counter(x["record"]["stop"] for x in calls),
            both=int(joint[m].sum()),
            changed_grade=int(np.logical_xor(*hit.T).sum()),
            changed_visible=sum(
                calls[i]["packet"] != calls[i + 1]["packet"]
                for i in range(0, len(data), 2)
            ),
            plain=int(hit[:, 0].sum()),
            second=int(hit[:, 1].sum()),
            n_positions=sum(x["position"] for x in calls),
            steps=sum(len(x["record"]["feedback"]) for x in calls),
        )
    dif = joint["choice"].astype(float) - joint["photo"]
    rng = np.random.Generator(np.random.PCG64(1200403))
    low, high = np.percentile(
        dif[rng.integers(0, N, (10000, N))].mean(axis=1), [2.5, 97.5]
    )
    repeated = []
    for row in data:
        a, b = (row["turns"][arm] for arm in ORDER)
        if b["plan"]["used"] == "photo":
            repeated.append(
                all(a[k] == b[k] for k in ("position", "packet", "marks", "record"))
            )
    return dict(
        modes=report,
        difference=float(dif.mean()),
        interval=[float(low), float(high)],
        gains=int((dif > 0).sum()),
        losses=int((dif < 0).sum()),
        repeat=len(repeated),
        stable=sum(repeated),
    )


def decide(by):
    equivalent = all(x["repeat"] == x["stable"] for x in by.values())
    maths = equivalent and all(by[g]["interval"][0] > 0 for g in s.NUMBERS)
    general = maths and by["science"]["difference"] >= -0.02
    return dict(photo_repeat=equivalent, arithmetic=maths, three_groups=general)


def grade(seal):
    tick = start("print-transfer-grade")
    if FINAL.exists():
        raise FileExistsError(FINAL)
    pack, rows = verify(seal)
    keys = learn.reference(
        s.TEST, pack["panels"], dict(stage="held", camera=pack["camera"])
    )
    by = {g: combine(g, [r for r in rows if r["group"] == g], keys) for g in s.GROUPS}
    print(
        c.save(
            FINAL, dict(source=seal, groups=by, qualifies=decide(by), cost=c.cost(tick))
        ),
        decide(by),
    )


if __name__ == "__main__":
    grade(*sys.argv[1:])
