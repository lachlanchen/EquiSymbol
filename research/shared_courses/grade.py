"""Keep distinct primary tasks, confidence limits, positive and transfer checks."""

from collections import Counter
import sys
from . import study as s, verify, ledger as lib, retention as r
from .emit import a, t, d
from .study import c


def main(pin, source, math):
    clock, b = s.begin(
        "score",
        *verify.CODE,
        *lib.CODE,
        s.R / "grade.py",
        c.check(s.path("verify"), pin),
        c.check(s.path("screen"), source),
        c.check(a.s.path("score"), lib.READING),
        c.check(t.s.path("score"), lib.TRANSLATION),
        c.check(d.s.path("result"), math),
    )
    check = s.read("verify", pin)
    doc = s.read("outputs", check["outputs"])
    trained = s.read("fit", doc["fit"])
    screen = s.read("screen", source)
    assert (
        trained["exposure"] == screen["exposure"]
        and check["terminal"] == doc["terminal"] == trained["terminal"]
    )
    for group in (doc, trained, screen):
        for f in group["files"]:
            s.file(group, f)
    rows = list(lib.reading(doc))
    rows.extend(lib.translated(doc))
    rows.extend(lib.calculated(doc, math))
    assert Counter(x["task"] for x in rows) == dict(
        read=1910, translate=918, calculate=3600
    )
    paired = r.comparison(rows)
    outcomes = lib.summaries(rows)
    assert len(paired) == len(outcomes) == 14 + 6 + 12
    info = outcomes["typeset/picture"]["shared"]
    assert info["parts"] == paired["typeset/picture"]["n"] == 329
    assert paired["typeset/picture"]["groups"] == 68
    verdict = r.decision(paired, info["complete"] / info["parts"])
    print("summary", verdict, flush=True)
    for tag in verdict["primary"]:
        print(tag, paired[tag], flush=True)
    s.finish(
        "score",
        clock,
        b,
        check=pin,
        outputs=check["outputs"],
        fit=doc["fit"],
        screen=source,
        reading=lib.READING,
        translation=lib.TRANSLATION,
        arithmetic=math,
        seed=s.SEED,
        draws=r.DRAWS,
        decision=verdict,
        outcomes=outcomes,
        paired=paired,
        files={lib.LEDGER: c.rows(s.W / lib.LEDGER, rows)},
        records=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
