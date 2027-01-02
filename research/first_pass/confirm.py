"""Check the activated command, menu and CPU path outside the source tree."""

from pathlib import Path
import subprocess
import os
from research.visual_dialogue import common as c
from tools import first_edition as new
from tools.field_edition import DESKTOP, CMD
from research.field_studio.installed import terminal
from research.first_pass import measure


def main():
    pin = "d18fc2d3afd18ba5a12a447267b0e231216c70c8522d7a4945edfb350854fdcf"
    assert len(os.sched_getaffinity(0)) == 1
    old = c.read(c.BASE / "field-studio/installed.json", new.PREVIOUS)
    v = c.read(measure.A / "application.json", pin)
    c.verify(v["bindings"])
    root = Path.home() / ".local"
    bin = root / "bin" / CMD
    menu = root / "share/applications" / DESKTOP
    assert (
        bin.readlink() == new.STAGE
        and c.sha(bin) == v["command"]
        and os.access(bin, os.X_OK)
    )
    assert (
        menu.is_file()
        and not menu.is_symlink()
        and menu.read_bytes().count(bytes(bin.readlink())) == 2
    )
    subprocess.run(["desktop-file-validate", menu], check=True)
    pair = terminal(bin)
    assert pair == old["cli"]
    record = dict(
        verified=True,
        stage="active",
        application=pin,
        previous=new.PREVIOUS,
        command=c.sha(bin),
        desktop=c.sha(menu),
        cli=pair,
        release=str(new.FILE.relative_to(new.ROOT)),
        bindings=c.pins(
            [
                measure.A / "application.json",
                "research/first_pass/confirm.py",
                "tools/first_edition.py",
                "tools/ilm-first-pass",
                "research/field_studio/installed.py",
            ]
        ),
    )
    print(
        "active",
        c.save(measure.A / "active.json", record),
        record["command"][:10],
        record["desktop"][:10],
        pair["text"],
    )


if __name__ == "__main__":
    main()
