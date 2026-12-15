"""Replay the MLQA rendering inventory in two isolated font environments."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def measure():
    from research.grade_stream_parallel import run, prior, read, sha

    data = run.base.extra
    assert sha(data.REPORT) == run.base.FRESH
    more = read(data.RESPONSE)
    assert sha(data.RESPONSE) == read(data.REPORT)["references"] and len(more) == 1203
    paint = prior.Shaper()
    out = []
    for row in more:
        p = paint(row["text"])
        exact = p.fingerprint == row["p_pixels"]
        offsets = list(p.offsets) == row["offsets"]
        out.append(
            dict(
                id=row["index"],
                language=row["language"],
                exact=exact,
                offsets=offsets,
                fonts=p.fonts,
                ink=p.fingerprint,
                expected=row["p_pixels"],
            )
        )
    print(json.dumps(dict(source=run.base.FRESH, references=sha(data.RESPONSE), cases=out)))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study():
    start = perf_counter()
    config = Path("research/fonts/recorded-print.conf").resolve()
    jobs = []
    for recorded in (False, True):
        env = os.environ.copy()
        env.pop("FONTCONFIG_FILE", None)
        if recorded:
            env["FONTCONFIG_FILE"] = str(config)
        output = subprocess.check_output(
            [sys.executable, "-m", "research.check_recorded_print", "--child"], env=env
        )
        jobs.append(json.loads(output))
    host, original = jobs
    assert host["source"] == original["source"] and host["references"] == original["references"]
    revisions = []
    totals = {}
    for a, b in zip(host["cases"], original["cases"], strict=True):
        assert (a["id"], a["language"], a["expected"]) == (b["id"], b["language"], b["expected"])
        assert b["exact"] and b["offsets"]
        report = totals.setdefault(
            a["language"],
            dict(cases=0, host_exact=0, host_offsets=0, recorded_exact=0, recorded_offsets=0),
        )
        report["cases"] += 1
        for key in ("exact", "offsets"):
            report["host_" + key] += int(a[key])
            report["recorded_" + key] += int(b[key])
        if not a["exact"] or not a["offsets"]:
            revisions.append(dict(**a, recorded=b["fonts"]))
    paths = sorted(Path("/usr/share/fonts/truetype/freefont").glob("*.ttf"))
    print(
        json.dumps(
            dict(
                measure=digest(__file__),
                config=digest(config),
                source=host["source"],
                references=host["references"],
                counts=totals,
                differences=revisions,
                filtered={f.name: digest(f) for f in paths},
                seconds=perf_counter() - start,
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["--child"]:
        measure()
    else:
        study()
