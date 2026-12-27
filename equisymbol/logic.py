"""Inspect one of the noncommercial Chinese logic readers on a new page.

Use the same optical weights, four-way scorer and output paths as the
registered trial. Loading a student never requires the teacher or its files.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from . import leaf
from .leaf.__main__ import arguments, take
from .quotes import ROOT, WEIGHTS, verified
from .united import Reader

AUDIT = "e5f8dcf444c81320f4f1bd7d6e7a3821a3bfdb816a776f2a6612d41a87e08fd7"
STUDENTS = ("labels", "mean", "cycle")


def endpoints(student, state_dir=None):
    if student not in STUDENTS:
        raise ValueError("Choose labels, mean or cycle")

    def record(name, pin):
        return verified("reading-cycle", name, pin)

    check = record("recount", AUDIT)
    result = record("result", check["result"])
    seal = record("seal", result["seal"])
    run = record("write", seal["write"])
    states = {k: record(k, pin) for k, pin in zip(STUDENTS, run["pins"], strict=True)}
    state = states[student]
    teacher = record("teacher", state["teacher"])
    course = record("course", teacher["course"])
    parent = verified("united-reading", "transfer", state["prior"])
    eye = verified("ink-span", "scan", course["scan"])
    outcome = result["sections"]["test"]
    if not (
        check["verified"]
        and check["matched"] == seal["checked"] == run["responses"] == 78000
        and check["teacher"]["training"] == teacher["covered"] == 11671
        and course["images"] == state["logic"] == 23136
        and outcome["n"] == 1389
        and len({v["state"] for v in states.values()}) == 3
        and all(
            t["initial"] == parent["final"]
            and t["total"] == 85836590
            and t["steps"] == 14918
            and t["teacher"] == state["teacher"]
            and t["schedule"] == state["schedule"]
            for t in states.values()
        )
    ):
        raise ValueError("Inconsistent terminal logic trial")

    stamp = dict(
        name="Logic " + student.title(),
        eye=eye["state"],
        reader=state["state"],
        coefficients=state["total"],
        decision=check["result"],
        audit=AUDIT,
        qualified=(student == "cycle" and result["decision"]["qualified"]),
        primary=student == "cycle",
        position=result["decision"]["position"] if student == "cycle" else None,
        test=outcome["models"][student]["solved"],
        questions=outcome["n"],
        execution="ordinary",
        source_cuts=True,
        use="Noncommercial research. This reader can return fluent but incorrect alternatives.",
    )
    camera = ROOT / "models/glyph-stream/ink-span/eye.safetensors"
    path = Path(state_dir or WEIGHTS) / "reading-cycle" / (student + ".safetensors")
    return stamp, camera, path


def restore(student="cycle", *, study=False, device="cpu", state_dir=None):
    if not study:
        raise ValueError("Supply --study for the local noncommercial comparison")
    stamp, eye, state = endpoints(student, state_dir)
    if not state.is_file():
        raise ValueError("Private research weights are required. See docs/leaf.md.")
    reader = Reader.restore(eye, stamp["eye"], state, stamp["reader"], device)
    return leaf.Desk(reader, stamp)


def main(args=None):
    flags = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False
    )
    flags.add_argument(
        "--student",
        choices=STUDENTS,
        default="cycle",
        help="Use one terminal noncommercial checkpoint",
    )
    choice, left = flags.parse_known_args(args)
    if any(v in ("-h", "--help") for v in left):
        flags.print_help()
    options = arguments(left)
    if options.execution != "ordinary":
        flags.error("The students use ordinary execution")
    if options.out and options.out.exists():
        flags.error("Choose a new directory")
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        desk = restore(
            choice.student,
            study=options.study,
            device=options.device,
            state_dir=options.state_dir,
        )
        if options.check:
            print(json.dumps(desk.stamp, allow_nan=False))
        elif options.serve:
            from .leaf.server import Application

            with Application(desk, options.port) as app:
                print(desk.stamp["name"], "·", desk.stamp["use"], file=sys.stderr)
                print(
                    f"Open http://{app.host}/ on this computer. Ctrl+C to close.",
                    flush=True,
                )
                try:
                    app.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            passage = take(options, "passage")
            if passage is None:
                raise ValueError("Supply the source or an intact photographed page")
            result = desk.read(
                passage, take(options, "ask"), options.option, fixed=options.fixed
            )
            result.save(options.out)
            print(json.dumps(result.report, allow_nan=False, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
