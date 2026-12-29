"""Recount measured calls, clocks and saved intact histories without a model."""

from collections import defaultdict
from hashlib import sha256
import json
from statistics import fmean
import sys
from zipfile import ZipFile

import numpy as np

from . import trial
from .trial import c, t, PATH, ROOT


def confirm(record):
    public = {k: v for k, v in record.items() if k not in {"seconds", "timing"}}
    return sha256(
        json.dumps(
            public, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def recount(rows):
    by = defaultdict(list)
    totals = [[], []]
    bill = [[], []]
    decisions = 0
    for d in sorted(rows, key=lambda p: p["domain"]):
        if d["index"] >= 4:
            assert [p["method"] for p in d["passes"]] == ["B"]
            continue
        expected = "ABBA" if d["ordinal"] % 2 == 0 else "BAAB"
        assert "".join(p["method"] for p in d["passes"]) == expected
        decisions += sum(v.get("decisions", 0) for v in d["passes"][0]["turns"])
        sums = [0.0, 0.0]
        for p in d["passes"]:
            j = "AB".index(p["method"])
            increments = p["seconds"] / 2
            totals[j].append(increments)
            sums[j] += increments
            a, b = p["boundary"]
            if a.get("boards") and b.get("boards"):
                f, g = a["boards"][0], b["boards"][0]
                assert g["uuid"] == f["uuid"]
                assert p["joules"] == (g["millijoules"] - f["millijoules"]) / 1000
                bill[j].append(p["joules"] / 2)
            else:
                assert p["joules"] is None
        by[d["domain"]].append((d["index"], sums[0] - sums[1]))
    assert len(by) == 5 and all(
        sorted(k for k, _ in r) == [0, 1, 2, 3] for r in by.values()
    )
    delta = np.array([[x for _, x in sorted(r)] for r in by.values()])
    gen = np.random.Generator(np.random.PCG64(512296))
    sub = gen.integers(0, 4, 200000).reshape(-1, 5, 4)
    points = np.sort(sum(delta[k, sub[:, k, :]].sum(-1) for k in range(5)) / 20)

    def locate(q):
        v = 9999 * q
        j = int(v)
        return float(points[j] + (v - j) * (points[j + 1] - points[j]))

    return dict(
        seconds=list(map(sum, totals)),
        joules=list(map(sum, bill)) if all(len(x) == 40 for x in bill) else None,
        ratio=sum(totals[0]) / sum(totals[1]),
        decisions=decisions,
        wins=int((delta > 0).sum()),
        seconds_saved_per_story=fmean(delta.flatten()),
        ci=[locate(0.025), locate(0.975)],
    )


def main(pin):
    out = PATH / "check.json"
    assert not out.exists()
    path = PATH / "trial.json"
    tick, body = t.begin(
        "conversation-replay-check", ROOT / "check.py", ROOT / "trial.py", path
    )
    pack = c.read(path, pin)
    c.verify(pack["bindings"])
    old = trial.obtain(pack["check"])
    stories, _, _ = t.panel()
    matches = total = 0
    ok = True
    for r, s in zip(pack["stories"], stories, strict=True):
        assert (r["domain"], r["ordinal"], r["index"]) == (
            s["domain"],
            s["ordinal"],
            s["index"],
        )
        with ZipFile(t.file(old, t.name(s["ordinal"]))) as z:
            prior = json.loads(z.read("records.json"))["results"]
        for p in r["passes"]:
            assert len(p["turns"]) == 4
            for i, k in enumerate(p["turns"]):
                item = prior[f"intact/{i}"]
                assert k["expected"] == (item is not None)
                if k["present"] and item is not None:
                    assert confirm(item) == k["prior"]
                    if k["exact"]:
                        assert k["prior"] == k["sha256"]
                        assert k["decisions"] == len(item["answer"]["feedback"])
                ok = ok and k["exact"]
                matches += int(k["exact"])
                total += 1
    probe = [s[k] for s in pack["notes"] for k in ("typed", "anonymous")]
    assert len(probe) == 8 and len(pack["histories"]) == 5 and pack["cancelled"]
    ok = ok and all(x["exact"] for x in probe)
    assert total == 640 and ok == pack["exact"]
    times = recount(pack["stories"])
    for k, v in times.items():
        if v is None:
            assert pack["timer"][k] is None
        else:
            np.testing.assert_allclose(v, pack["timer"][k], rtol=1e-12, atol=1e-12)
    assert (ok and times["ci"][0] > 0) == pack["available"]
    c.verify(body)
    print(
        "check",
        c.save(
            out,
            dict(
                stage="check",
                bindings=body,
                trial=pin,
                compared=total,
                matched=matches,
                identical=ok,
                scores=times,
                available=pack["available"],
                clocked_stories=20,
                probe_matches=sum(x["exact"] for x in probe),
                cost=c.cost(tick),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
