"""Validate an isolated desktop on the shared workstation from another directory."""

from pathlib import Path
import os
import sys

from equisymbol.field_studio.release import ACTIVE
from research.visual_dialogue import common as c
from research.ready_studio import workspace as clients
from research.field_studio import browser, installed
from research.field_batches import launch
from tools import field_bundle as create

E = c.BASE / "field-bundle"
W = c.HOME / "field-bundle"
STAGE = "check"


def isolated(root, pin):
    # Check the inventory, including the external snapshot and installed fonts.
    receipt = create.port.verify(root, expected=pin)
    core, _ = create.BASE.manifest(root)
    add, _ = create.port.inventory(root)
    all_files = {**core["files"], **add["files"]}
    listed = {str(create.BASE.MANIFEST), str(create.port.MANIFEST), *all_files}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert not any(
        k.startswith(("tests/", "data/", "evidence/", "paper/", "datasets/"))
        for k in actual
    )
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert len(actual) == receipt["files"] and listed == actual
    assert receipt["bytes"] == sum((root / k).stat().st_size for k in actual)
    assert sum(
        (root / k).samefile(create.ROOT / k) for k in create.files(ACTIVE.flags())
    ) == len(list(create.files(ACTIVE.flags())))
    return dict(
        **receipt,
        revision=core["revision"],
        snapshot=sum(row[0] for row in core["base"].values()),
        fonts=sum(row[0] for row in core["fonts"].values()),
        extra=list(create.files(ACTIVE.flags())),
        private_records=False,
    )


def main(pin):
    os.umask(0o077)
    clock = c.start()
    rec = E / "check.json"
    assert not rec.exists()
    final = c.read(create.FINAL, pin)
    live = c.read(launch.T / "installed.json", final["installed"])
    assert live["verified"] and live["command"] == final["command"]
    issued, quick = installed.load_trial(live["trial"])
    assert live["enabled"] == issued["enabled"]
    W.mkdir(mode=0o700, exist_ok=True)
    assert not W.stat().st_mode & 0o077
    root = Path(W / "edition").absolute()
    assert root.resolve() == root and not root.is_symlink()
    if root.exists():
        # Never replace an existing edition during a check.
        doc = create.port.verify(root, external=False)
        spec, previous = create.port.inventory(create.READER)
        assert previous == create.PRIOR
        extra = create.table(create.ROOT, pin)
        assert not extra.keys() & spec["files"].keys()
        spec["files"].update(extra)
        assert create.port.inventory(root)[0] == spec
    else:
        doc = create.create(root, pin)
    package = isolated(root, doc["sha256"])
    print("edition", package["sha256"], package["files"], flush=True)
    b = c.pins(
        [
            E / "protocol.md",
            create.FINAL,
            launch.T / "trial.json",
            launch.T / "installed.json",
            "tools/field_bundle.py",
            "research/field_batches/shipping.py",
            "tests/test_field_bundle.py",
            "research/field_batches/launch.py",
            "research/field_studio/browser.py",
            "research/field_studio/installed.py",
            "research/ready_studio/workspace.py",
        ]
    )
    exe = root / "tools/ilm-field-studio"
    assert c.sha(exe) == final["command"]
    cli = installed.terminal(exe)
    assert cli["text"] == quick["check"]["desktop"]["text"]
    assets = {}
    fields = {}
    basics = {}
    with clients.actual(exe, fields) as (br, url, _):
        for i, lang in enumerate(("en", "zh")):
            with clients.page(br, url, lang, fields) as pg:
                browser.menu(pg, ACTIVE)
                _, item = clients.simple(pg, i)
                assert (
                    item["reused"] == quick["check"][("desktop", "phone")[i]]["reused"]
                )
                basics[lang] = item
        with clients.page(br, url, "en", fields) as pg:
            samples = browser.test_page(pg, "linked", assets, issued["samples"], ACTIVE)
            assert set(samples["checked"]) == set(issued["samples"])
    assert fields["cuda"] and fields["closed"] and fields["local_requests"]
    after = create.port.verify(root, external=False)
    assert after == doc
    c.verify(b)
    cost = c.cost(clock)
    assert cost["wall_s"] < 1800 and cost["memory.swap.peak"] == "0"
    record = dict(
        verified=True,
        stage=STAGE,
        bindings=b,
        batch=pin,
        installation=final["installed"],
        package=package,
        cli=cli,
        browser=fields,
        samples=samples,
        quick=basics,
        command=c.sha(exe),
        controller=cost,
    )
    print(rec, c.save(rec, record), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
