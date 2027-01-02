"""Freeze the full 2,752 requests, native streams and elapsed times before scoring."""

from zipfile import ZipFile
from functools import lru_cache
from collections import Counter
import sys
from pathlib import Path
from . import study as s, emit, jobs
from .study import c

JOBS = "638e0d134668bcd2834400d66310d62681cf92b1ec0f9db4952846d18f543946"


def verify(arm, run, source):
    from equisymbol.paired_stream import PairedStrip
    from equisymbol.column_reading.scan import verify as pixel_check
    from equisymbol.pictured_reading.desk import picture

    tasks = s.lines("requests.jsonl.gz", source)
    stats = Counter()
    used = set()
    stamps = set()
    rows = s.lines(arm + ".jsonl.gz", run)
    with ZipFile(s.W / (arm + ".zip")) as z:

        @lru_cache(maxsize=48)
        def get(key):
            data = z.read(key + ".eqr")
            assert c.digest(data) == key
            return PairedStrip.loads(data)

        @lru_cache(maxsize=2)
        def image(sha):
            return picture(c.check(s.W / (sha + ".png"), sha))

        for rec, (q, view, mode, value) in zip(
            rows, emit.plan(arm, tasks), strict=True
        ):
            assert (
                rec["arm"] == arm
                and rec["view"] == view
                and rec["id"] == q["id"]
                and rec["layout"] == mode
            )
            assert (
                rec["request"] == c.digest(q["request"])
                and rec["screen"] == q["screen"]
            )
            assert rec["source"] == (
                rec["screen"] if isinstance(value, Path) else c.digest(value)
            )
            stats["requests"] += 1
            if "error" in rec:
                assert not rec["streams"]
                stats["errors"] += 1
                continue
            ids = rec["streams"]
            trace = rec["trace"]
            used.update(ids.values())
            for k, uid in ids.items():
                stream = get(uid)
                assert len(stream) == len(rec["text"][k])
            assert (
                trace["operation"] == "answer"
                and trace["path"]
                == {"table": "table", "quick": "quick", "page": "writer"}[arm]
            )
            if trace.get("status") == "declined":
                stats["declined"] += 1
            assert ids["input"] == trace["input_sha256"]
            assert ids.get("answer") == trace.get("reply_sha256")
            assert ids["question"] == trace["question_sha256"]
            if arm != "quick":
                assert ids.get("citation") == trace.get("citation_sha256")
            full = get(ids["input"])
            if isinstance(value, Path):
                cuts = trace["picture"]["cuts"]
                # Check each unique source and proposed partition in full.
                stamp = (q["screen"], ids["input"], c.digest(str(cuts)))
                if stamp not in stamps:
                    pixel_check(image(q["screen"]), full, cuts)
                    stamps.add(stamp)
                stats["pictures"] += 1
            if "answer" in ids:
                a, b = trace["bounds"]
                answer = get(ids["answer"])
                quote = get(ids["citation"])
                assert (
                    0 <= a < b <= len(full)
                    and full.select(a, b) == quote
                    and quote.reading == answer.reading
                )
                if arm == "table":
                    assert quote == answer
                assert (
                    rec["text"]["input"][a:b]
                    == rec["text"]["answer"]
                    == rec["text"]["citation"]
                )
                stats["complete_span"] += 1
                stats["both_tracks"] += int(answer == quote)
            else:
                assert "citation" not in ids and trace.get("bounds") is None
        assert len(z.namelist()) == len(used) == run["unique_streams"]
        stats.update(distinct=len(used), verified_camera_partitions=len(stamps))
        get.cache_clear()
        image.cache_clear()
    assert stats["requests"] == run["total"]
    return stats


def main(*pins):
    t, b, source = s.begin(
        "freeze",
        [
            s.R / "freeze.py",
            s.R / "jobs.py",
            s.R / "emit.py",
            *[s.path(a) for a in jobs.MODES],
        ],
        "jobs",
        JOBS,
    )
    cases = {}
    active = dict(zip(jobs.MODES, pins, strict=True))
    phases = {k: s.read(k, pin) for k, pin in active.items()}
    assert len({p["fit"] for p in phases.values()}) == 1 and all(
        p["jobs"] == JOBS for p in phases.values()
    )
    for k, run in phases.items():
        cases[k] = verify(k, run, source)
        print(k, cases[k], flush=True)
    assert sum(x["requests"] for x in cases.values()) == 2752
    s.finish(
        "freeze",
        t,
        b,
        {},
        modes=active,
        audited=cases,
        fit=phases["table"]["fit"],
        requests=JOBS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
