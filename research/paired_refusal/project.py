"""Apply only the more conservative cutoff to the frozen Page proposals."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.answer_address import emit, seal
from . import study as s, fit
from .study import c, orig


def archived():
    valid = orig.read("verification", s.BASE)
    review = orig.read("result", valid["result"])
    assert (
        review["verified"]
        and valid["verified"]
        and review["decision"]["selected"] == "page"
    )
    freeze = orig.read("freeze", review["freeze"])
    d = seal.read(freeze["read"])
    assert freeze["verified"] and d["calibration"] == s.CAL
    return review, d


def update(z, cuts):
    g = z["gate"]
    cutoff = cuts[g["script"]]
    assert cutoff >= g["cutoff"] and g["declined"] == (z["response"] is None)
    decline = g["log_odds"] < cutoff
    assert not g["declined"] or decline
    return dict(
        z,
        gate=dict(g, cutoff=cutoff, declined=decline),
        response=None if decline else z["response"],
    )


def project(source, old, new):
    votes, retained = Counter(), Counter()
    a, h = emit.panels()
    with ZipFile(orig.file(source, emit.IMAGES)) as z:
        assert z.testzip() is None
        pictures = seal.old.Pictures(z)
        for x, (meta, body) in zip(
            orig.rows(source, emit.DATA), seal.feed(a, h), strict=True
        ):
            assert all(x[k] == v for k, v in meta.items())
            if x.get("error") is not None:
                votes["failed"] += 1
                yield dict(meta, error=x["error"])
                continue
            p = x["parts"]["page"]
            q = update(p, new)
            seal.check(p, x, pictures, old, body)
            label = seal.check(q, x, pictures, new, body)
            votes[label] += 1
            if q["response"] is not None:
                assert q["response"] == p["response"]
                retained[label] += 1
            elif p["response"] is not None:
                retained["withheld"] += 1
            else:
                retained["previous_decline"] += 1
            yield dict(meta, answer=q)
    assert sum(votes.values()) == 11310
    report.update(actions=dict(votes), retention=dict(retained))


report = {}


def main(pin, base):
    assert base == s.BASE
    t, b = s.begin(
        "projection",
        s.R / "project.py",
        s.R / "fit.py",
        orig.R / "emit.py",
        orig.R / "seal.py",
        orig.R / "grade.py",
        orig.calc.R / "seal.py",
    )
    _, d = archived()
    _, prev = fit.cached()
    fixed = s.read("fit", pin)
    new = fit.live.assets(s.file(fixed, "reader.json"), fixed["files"]["reader.json"])[
        0
    ]
    assert (
        fixed["cuts"] == new["cuts"]
        and orig.c.sha(orig.W / "page.json") == fixed["original"]
    )
    assert dict(prev, cuts=new["cuts"]) == new
    file = "decisions.gz"
    rows = c.rows(s.W / file, project(d, prev["cuts"], new["cuts"]))
    print(report, flush=True)
    s.finish(
        "projection",
        t,
        b,
        verified=True,
        fit=pin,
        previous=base,
        files={file: rows},
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
