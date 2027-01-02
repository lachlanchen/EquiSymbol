"""Check the staged command on the batch and with the app in a foreground window."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
from research.field_batches import launch
from research.field_studio import installed, browser
from research.ready_studio import workspace as clients
from tools import first_edition as install
from . import measure as m


def batch(exe, original, trial, expected, b):
    with TemporaryDirectory() as d:
        root = Path(d)
        assert not root.resolve().is_relative_to(Path.cwd())
        caller = root / "client"
        caller.mkdir()
        request, _, examples, setup = launch.jobs(root, original, trial)
        b.update(examples)
        process, rows = launch.execute(
            exe, caller, ["--batch", "../list.jsonl", "--out", "all"], None, [0]
        )
        read = launch.read_results(caller / "all", request, rows)
        assert read["loads"] == [1, 5] and read["reused"] == 6
        assert read["packets"] == 62 and len(rows) == 24
        assert all(
            x[k] == y[k]
            for x, y in zip(read["items"], expected, strict=True)
            for k in m.FIELDS
        )
        print("batch", len(rows), read["packets"], flush=True)
        return dict(
            rows=len(rows),
            packets=read["packets"],
            links=read["reused"],
            loaded=read["loads"],
            seconds=process["wall_s"],
            source=m.c.sha(setup),
        )


def main(pin):
    t, b, expected, trial, original = m.begin("application")
    assert install.PANEL == pin
    r = m.c.read(m.A / "panel.json", pin)
    assert r["eligible"] and all(r["criteria"].values())
    m.c.verify(r["bindings"])
    old = m.c.read(launch.T / "installed.json", install.PREVIOUS)
    m.c.verify(old["bindings"])
    assert old["verified"] and old["trial"] == m.c.sha(launch.T / "trial.json")
    b.update(
        m.c.pins(
            [
                m.R / "application.py",
                m.A / "panel.json",
                m.A / "cold.json",
                "tools/first_edition.py",
                "tools/field_edition.py",
                "tools/ilm-first-pass",
                "research/field_studio/browser.py",
                "research/field_studio/installed.py",
                "research/ready_studio/workspace.py",
            ]
        )
    )
    exe = install.STAGE
    if not exe.is_symlink():
        exe.symlink_to(install.FILE)
    assert exe.readlink() == install.FILE and os.access(exe, os.X_OK)
    assert installed.terminal(exe) == old["cli"]
    batch_result = batch(exe, original, trial, expected, b)
    fields = {}
    checked = {}
    quick = {}
    ink = installed.assets_of(trial)
    assets = {}
    with clients.actual(exe, fields) as (br, url, _):
        for i, lang in enumerate(("en", "zh")):
            with clients.page(br, url, lang, fields) as pg:
                browser.menu(pg, installed.ACTIVE)
                _, answer = clients.simple(pg, i)
                assert all(
                    answer[k] == old["quick"][lang][k]
                    for k in ("reused", "bounds", "text")
                )
                quick[lang] = answer
        for lang in ("en", "zh"):
            with clients.page(br, url, lang, fields) as pg:
                trace = browser.test_page(
                    pg, "app-" + lang, ink, trial["samples"], installed.ACTIVE
                )
                assert set(trace["checked"]) == set(trial["samples"])
                checked[lang] = trace
    assert fields["closed"] and fields["cuda"] and fields["local_requests"]
    for key, v in ink.items():
        if key.startswith("app-"):
            assert Path(key).name == key
            f = m.W / key
            if not f.exists():
                m.c.install(f, lambda out: out.write(v))
            assets[key] = m.c.sha(f)
            assert assets[key] == m.c.digest(v)
    m.save(
        "application",
        t,
        b,
        panel=pin,
        previous=install.PREVIOUS,
        service=fields,
        assets=assets,
        quick=quick,
        checked=checked,
        batch=batch_result,
        command=m.c.sha(exe),
        ready=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
