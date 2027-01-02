"""Run the staged program through its CPU command, file and browser entry points."""

from pathlib import Path
import sys
from zipfile import ZipFile

from research.field_studio import installed
from tools import table_edition as launch

from . import (
    study as s,
    browser,
    commands,
    drawings,
    jobs,
    illustrate,
    emit,
    freeze,
    grade,
)
from .study import c


def choose(books, roster, truth):
    """First displayed row and first absent in each language, irrespective of correctness."""
    for lg in s.LANG:
        page = next(x for x in books if x["lang"] == lg and x["collection"] == "hall")
        selected = []
        for item in books:
            if item["screen"] != page["screen"]:
                continue
            k = item["id"]
            if truth[k]["row"] not in (0, None):
                continue
            pair = roster["picture", k], roster["typed", k]
            assert all(
                "error" not in x for x in pair
            ), "One of the original browser examples failed"
            selected.append((*pair, item["request"]))
        assert len(selected) == 4
        assert [truth[rec["id"]]["role"] for rec, _, _ in selected] == [
            "address",
            "local",
            "office",
            "absent",
        ]
        yield page, selected


def main(pin):
    t, b, verified = s.begin(
        "deploy",
        [
            *emit.CODE,
            *[
                s.R / (p + ".py")
                for p in (
                    "grade",
                    "freeze",
                    "deploy",
                    "browser",
                    "illustrate",
                    "drawings",
                    "commands",
                )
            ],
            illustrate.BRONZE,
            "tools/table_edition.py",
            "tools/prepare_table_faces.py",
            "tools/first_edition.py",
            "tools/field_edition.py",
            "research/ready_studio/workspace.py",
            "research/field_studio/installed.py",
            "research/field_studio/browser.py",
            "research/field_batches/launch.py",
            s.E / "interface.py",
            s.E / "table.js",
            s.E / "table.css",
            s.path("grade"),
            s.path("table"),
            s.path("freeze"),
            s.path("forms"),
            s.path("fit"),
            s.WEIGHTS / "selector.safetensors",
            s.WEIGHTS / "model.json",
        ],
        "labels",
        pin,
    )
    decision = verified["grade"]
    eligible, active = launch.verified(decision)
    a = s.read("grade", decision)
    bound = s.read("freeze", a["freeze"])
    assert eligible == a["eligible"]
    run = s.read("table", bound["modes"]["table"])
    old = c.read(c.BASE / "field-studio/installed.json", active["previous"])
    records = {(x["view"], x["id"]): x for x in s.lines("table.jsonl.gz", run)}
    tests = list(
        choose(
            s.lines("requests.jsonl.gz", s.read("jobs", freeze.JOBS)),
            records,
            grade.anatomy(),
        )
    )
    with ZipFile(s.W / "table.zip") as saved:
        for _, samples in tests:
            for screen, typed, _ in samples:
                for entry in (screen, typed):
                    for h in entry["streams"].values():
                        assert c.digest(saved.read(h + ".eqr")) == h
    exe = launch.stage(not eligible)
    assert exe.is_absolute() and Path(exe).parent == s.W.resolve()
    baseline = installed.terminal(exe)
    assert all(baseline[k] == active["cli"][k] for k in ("text", "bounds"))
    print("prior CPU ok", flush=True)
    singles = [commands.single(exe, x) for x in tests]
    print("single", len(singles), flush=True)
    article = commands.batch(exe, tests)
    unusual = drawings.compare(exe)
    print("drawings", [r["both_planes"] for r in unusual["rows"]], flush=True)
    visit, service = browser.visit(exe, tests, not eligible, old)
    output = {v["screenshot"]: c.sha(s.W / v["screenshot"]) for v in visit.values()}
    ready = bool(
        all(v.get("reopened_answer") for v in visit.values())
        and article["reused"] == 8
        and len(singles) == 2
    )
    s.finish(
        "deploy",
        t,
        b,
        output,
        measure=pin,
        grade=decision,
        eligible=eligible,
        trial=not eligible,
        prior=jobs.ACTIVE,
        cli=baseline,
        command=c.sha(exe),
        single=singles,
        batch=article,
        drawings=unusual,
        browser=visit,
        service=service,
        ready=ready,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
