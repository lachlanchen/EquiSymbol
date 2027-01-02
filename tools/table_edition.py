"""Verify the research release before staging or switching the local application."""

from argparse import ArgumentParser
from pathlib import Path
from shlex import quote
import os
import json

from tools import (
    first_edition as first,
    field_edition as original,
    prepare_table_faces as faces,
)

ROOT = original.ROOT
TRIAL = ROOT / "evidence/stream-v1/reading-tables"
STAGE = ROOT / ".local/stream-v1/reading-tables" / original.CMD
SOURCE = ROOT / "tools/ilm-table-studio"
PREVIOUS = "22691df7381b6d4462b0f0835dbbe72ace97cccb1abc65abdb58be0d82abc469"
MODEL = "a673214ffc9f596ffff1294bccfdd602a6277ffe37d0152da8c972c5e66d2bb2"


def record(name, pin):
    data = json.loads(faces.checked(TRIAL / (name + ".json"), pin))
    first.require(data["stage"] == name and data["verified"], "Incomplete release")
    for path, digest in data["bindings"].items():
        faces.checked(ROOT / path, digest)
    return data


def verified(pin):
    grade = record("grade", pin)
    closure = record("freeze", grade["freeze"])
    reader = record("table", closure["modes"]["table"])
    prior = json.loads(faces.checked(first.TRIAL / "active.json", PREVIOUS))
    first.require(reader["fit"] == MODEL, "Incorrect model")
    terminal = record("fit", MODEL)
    faces.prepare()
    for f, h in terminal["files"].items():
        faces.checked(STAGE.parent / f, h)
    model = json.loads(
        faces.checked(ROOT / "models/reading-tables/model.json", terminal["model"])
    )
    faces.checked(ROOT / "models/reading-tables/selector.safetensors", model["weights"])
    first.require(
        prior["stage"] == "active" and prior["verified"],
        "Reader needs the previous release",
    )
    criteria = grade["criteria"]
    ok = all(
        z[k]
        for z in criteria.values()
        for k in ("advantage", "quality", "refusals", "replay")
    )
    first.require(
        set(criteria) == {"hall_en", "hall_tc"} and ok == grade["eligible"],
        "Unverified deployment condition",
    )
    return ok, prior


def canonical(trial):
    template = SOURCE.read_text().splitlines(keepends=True)
    old = [x for x in template if x.startswith("root=")]
    first.require(len(old) == 1, "Unexpected studio launcher")
    content = "".join(template).replace(old[0], "root=" + quote(str(ROOT)) + "\n")
    first.require(content.count("sys.exit(enter())") == 1, "Unsupported entry point")
    return content.replace(
        "sys.exit(enter())", f"sys.exit(enter(trial={trial!r}))"
    ).encode()


def stage(trial):
    wanted = canonical(trial)
    if not STAGE.exists() and not STAGE.is_symlink():
        with STAGE.open("xb") as f:
            f.write(wanted)
        STAGE.chmod(0o700)
    first.require(
        not STAGE.is_symlink()
        and STAGE.read_bytes() == wanted
        and os.access(STAGE, os.X_OK),
        "Local stage changed",
    )
    return STAGE


def desktops(pin, restore=False):
    prior = json.loads(faces.checked(first.TRIAL / "active.json", PREVIOUS))
    (_, current), (_, menu) = first.desktops(prior["application"], restore=restore)
    updated = menu.replace(bytes(current), bytes(STAGE))
    first.require(updated.count(bytes(STAGE)) == 2, "Unexpected menu format")
    if not restore:
        report = record("deploy", pin)
        eligible, _ = verified(report["grade"])
        first.require(
            eligible and report["eligible"] and not report["trial"] and report["ready"],
            "The table study did not authorize replacing the current installation",
        )
        first.require(
            report["service"]["closed"]
            and not report["service"]["cuda"]
            and report["service"]["local_requests"]
            and all(report["browser"][x].get("reopened_answer") for x in ("en", "zh"))
            and report["batch"]["reused"] == 8
            and len(report["single"]) == 2,
            "Browser or CLI checks are incomplete",
        )
        first.require(
            original.digest(stage(False)) == report["command"], "Wrong command"
        )
    return (current, STAGE), (menu, updated)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    result = original.switch(
        Path.home() / ".local",
        *desktops(args.release, args.restore),
        restore=args.restore,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
