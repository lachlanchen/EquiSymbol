"""Run two public processes in series. Only the parent compares closed replies."""

from __future__ import annotations

import fcntl
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from research.visual_dialogue import common as c
from research.vision_paths import gpu_lock
from . import assemble as a

LIVE = a.W / "trial"
CLI = LIVE / "typed"
FOLDER = LIVE / "online"
OLD = c.BASE / "visual-input/room/untouched.json"
EARLIER = c.HOME / "visual-input/room/untouched"
CAMERA = a.E / "camera.json"
SCREEN = a.C / "screen.py"


def same(x, y):
    def get(path):
        record = c.read(path / "reply.json")
        for name, pin in record["files"].items():
            c.check(path / name, pin)
        return record

    left, right = get(x), get(y)
    q = left["files"]
    f = right["files"]
    return dict(
        first=left["text"],
        second=right["text"],
        marks=left["answer"] == right["answer"],
        same_stop=left["stop"] == right["stop"],
        same_display=all(
            q[k] == f[k]
            for k in ["answer.png", "answer.eqg", "decisions.png", "decisions.eqg"]
        ),
        same_question=q["question.png"] == f["question.png"],
        same_page=q.get("page.png") == f.get("page.png"),
    )


def generation():
    # The child has its own local path for its GPU lock. Hold the shared
    # workstation lock over both children as well. No training asset is mounted.
    local = a.BOX / ".local/multimodal/ilm_gpu0.lock"
    with gpu_lock().open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = perf_counter()
        output = a.command(
            "equisymbol.reading",
            "--model",
            "public",
            "--device",
            "0",
            "--replay",
            "--text",
            "Translate into Chinese: The last train leaves at seven.",
            "--out",
            str(CLI.resolve()),
        )
        cli_s = perf_counter() - started
        assert Path(output["glyphs"]).read_bytes() == (CLI / "answer.eqg").read_bytes()
        subprocess.run(
            [sys.executable, "-B", "-u", "-", str(FOLDER.resolve())],
            input=SCREEN.read_bytes(),
            cwd=a.BOX,
            env=a.environment(),
            check=True,
            timeout=2090,
        )
        with local.open("r") as own:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert local.stat().st_size == 0
            local.unlink()
    return cli_s


def run(install, optics, prior):
    clock = c.start()
    bundle = c.read(a.RECORD, install)
    measured = c.read(CAMERA, optics)
    c.verify(bundle["bindings"])
    c.verify(measured["bindings"])
    c.check(OLD, prior)
    a.verify(bundle["files"])
    if LIVE.exists():
        raise FileExistsError(LIVE)
    files = c.pins(
        [a.RECORD, CAMERA, OLD, SCREEN, a.C / "visit.py", a.C / "assemble.py"]
    )
    cli_s = generation()
    a.verify(bundle["files"])
    c.verify(files)
    report = c.read(FOLDER / "browser.json")
    assert report["about"]["edition"] == "public" and report["about"]["adapter"] is None
    assert all(bundle["files"].get(k) == v for k, v in report["sources"].items())
    cli = same(CLI, FOLDER / "typed")
    prior = c.read(OLD, prior)
    results = {}
    for key in ("travel-a", "travel-b"):
        for name, pin in prior["files"].items():
            if name.startswith(key + "/"):
                c.check(EARLIER / name, pin)
        results[key] = same(EARLIER / key, FOLDER / key)
    if not all(x["same_question"] and x["same_page"] for x in results.values()):
        raise ArithmeticError("Mismatched inputs")
    panels = report["cases"]
    assert len(panels) == 13
    for key, row in panels.items():
        for name, pin in row["files"].items():
            c.check(FOLDER / key / name, pin)
    typed = [panels[k] for k in ("typed", "tokens", "glyph")]
    equivalent = all(
        len({x["files"][name] for x in typed}) == 1
        for name in (
            "answer.eqg",
            "answer.png",
            "decisions.eqg",
            "decisions.png",
            "question/glyphs.eqg",
        )
    )
    transfer = (
        panels["again"]["files"]["page/glyphs.eqg"] == typed[0]["files"]["answer.eqg"]
    )
    summary = dict(
        checkouts=bundle["commit"],
        browser=report,
        cli=cli,
        cli_s=cli_s,
        original=results,
        same_typed=equivalent,
        answer_as_page=transfer,
        complete=sum(int(x["complete"]) for x in panels.values()),
        fit_for_use=bool(
            equivalent
            and transfer
            and cli["marks"]
            and cli["same_display"]
            and all(g["pixel_exact"] == 16 for g in measured["groups"].values())
        ),
        files={
            str(p.relative_to(LIVE)): c.sha(p)
            for p in sorted(LIVE.rglob("*"))
            if p.is_file()
        },
        bindings=files,
        cost=c.cost(clock),
    )
    c.save(a.E / "result.json", summary)
    print("Public edition", summary["fit_for_use"], summary["complete"], results)


if __name__ == "__main__":
    run(*sys.argv[1:])
